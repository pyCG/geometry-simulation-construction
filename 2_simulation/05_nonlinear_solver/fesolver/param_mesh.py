"""The parametric mesh X(p) of the tailored mesh (10_JP_TailoredMesh, the increment "parametric mesh X(p)" of tailored_mesh.py):
one connectivity over a region of the design space, node positions as a function of p = (a, b, c, e_x, e_y, gamma, h).

How it works, in plain words
  topology(case)        meshes the case at its own design with the free mesher and writes down everything that fixes the
                        connectivity: the solid's facets, the plan arrangement (vertices, edges, cells with their corners, tip
                        and faces), the interval count of every plan edge (the integer program's answer), the spoke counts, the
                        element layers and the final element array.
  mesh_at(case, p, topo) meshes the design p with the same mesher, but the interval counts are not chosen again: every plan edge
                        and every spoke gets the count of the base design through the mesher's ``counts`` argument. Before the
                        counts are taken, the plan arrangement of p is compared with the base one; when it differs (a cut appears or goes,
                        a cell gets another corner, a tip is no longer sharp) TopologyLost is raised with what changed. After
                        meshing, the element array is compared with the base one (it must be identical, node for node).
  node_sensitivities    dX/dp by central differences of mesh_at with the frozen topology.
  region                the largest change of each parameter (+- k %) for which the topology is kept.

Why central differences and not the exact derivatives of waterbomb/symmetric/derivatives.py: the mesher is not differentiable.
It snaps points (support lines within geometry.SNAP of a corner), takes integer decisions (cuts at tips and strips, corners of a
cell above CORNER_DEG, the integer program) and smooths the plan by Jacobi sweeps that keep a move only when the quality does not
drop and stop at a tolerance. With the topology frozen the integer decisions are fixed, so X(p) is smooth wherever the
smoothing takes the same accepted moves; node_sensitivities checks this by halving the step. The exact derivatives of the
geometry still serve as a reference: the mesh nodes that sit on the solid's vertices must move as the vertices do.

How the counts are given (user, 28 Nov 2026: "do all points"): mesh_at passes the recorded plan topology of every body meshed
on its own (swept_mesh.plan_topology: arrangement, edge counts, spoke counts) as ``counts`` to run.mesh_case ->
swept_mesh.mesh_assembly_swept -> mesh_solid_swept, keyed by the module index. The mesher compares the plan arrangement of p with
the recorded one, checks the counts against the rules of every cell and skips the integer program (swept_mesh.given_intervals).
The earlier form, a temporary wrapper of swept_mesh.assign_intervals that matched the parts by meshing order, is gone.

The node planes of the tailored profile follow h: tailored_mesh.textile takes the recorded textile layers as fractions of h,
so at another h the node plane stays on the textile (at the same fraction of the thickness).

The support lines of the case are written as fixed absolute points; for another design they would fall off their facets. topology
records each end as a place on its facet (a polygon edge and its parameter t, else a triangle and its weights: the ``rel`` that
geometry.follow_lines reads), so the lines move with the facets."""
from __future__ import annotations

import copy
import time

import numpy as np

PARAMS = ("a", "b", "c", "e_x", "e_y", "gamma", "h")


class TopologyLost(ValueError):
    """The mesh of p cannot keep the base topology; ``reason`` is one of "solid" (the facets of the solid changed),
    "arrangement" (the plan arrangement changed), "counts" (the base counts break a cell rule or a prescribed division here, swept_mesh.given_intervals),
    "mesher" (the mesher refused the mesh, e.g. an element with scaled Jacobian <= 0) or "connectivity" (the element array
    differs)."""

    def __init__(self, msg, reason):
        super().__init__(msg)
        self.reason = reason


# ─── the parameters ────────────────────────────────────────────────────────────────────────────

def params_of(case):
    """The design parameters of the case as an array in the order PARAMS."""
    p = case["parameters"]
    return np.array([float(p[k]) for k in PARAMS])


COUPLINGS = ("none", "flat")


def coupled(topo, p, coupling="none"):
    """The parameters the mesh is built with: p itself ("none"), or ("flat") p with c moved by the change of the flat rule
    c_flat(a, gamma) = a (1 - sin gamma) / cos^2 gamma = a / (1 + sin gamma) (geometry.flat_c) since the base design, so that a
    and gamma keep the module as flat as the base one. The swept mesher needs vertical walls: alone, a change of a, c or gamma
    tilts the end walls and the plan arrangement changes (28 Nov 2026, WB2.0 tailored: already at +-1 %)."""
    if coupling not in COUPLINGS:
        raise ValueError(f"coupling {coupling!r}: one of {COUPLINGS}")
    p = np.asarray(p, float).copy()
    if coupling == "flat":
        from .geometry import flat_c
        p0 = topo["p0"]
        ia, ic, ig = PARAMS.index("a"), PARAMS.index("c"), PARAMS.index("gamma")
        p[ic] = p[ic] + flat_c(p[ia], p[ig]) - flat_c(p0[ia], p0[ig])
    return p


def flat_chain(p0):
    """(dc/da, dc/dgamma) of the flat rule c_flat = a / (1 + sin gamma) at p0: the chain rule of the coupling "flat"."""
    a, g = p0[PARAMS.index("a")], p0[PARAMS.index("gamma")]
    s = np.sin(g)
    return 1.0 / (1.0 + s), -a * np.cos(g) / (1.0 + s) ** 2


def _as_dict(p):
    if isinstance(p, dict):
        return {k: float(v) for k, v in p.items()}
    p = np.asarray(p, float)
    if p.shape != (len(PARAMS),):
        raise ValueError(f"p: {len(PARAMS)} values in the order {PARAMS}")
    return dict(zip(PARAMS, (float(v) for v in p)))


# ─── the support lines as places on their facets ─────────────────────────────────────────────

def _place_on_facet(solid, facet, q, tol=1e-6):
    """``rel`` of the point q on the facet: {"edge": [i, j], "t": t} when q lies on a polygon edge, else {"tri": [i, j, k],
    "w": [w_i, w_j, w_k]} in a fan triangle of the facet (geometry._rel_point reads both)."""
    X = np.asarray(solid["X"], float)
    f = solid["faces"][int(facet)]
    q = np.asarray(q, float)
    scale = float(np.linalg.norm(np.ptp(X, axis=0)))
    for k in range(len(f)):
        i, j = int(f[k]), int(f[(k + 1) % len(f)])
        a, b = X[i], X[j]
        e = b - a
        t = float((q - a) @ e / (e @ e))
        if -1e-9 <= t <= 1 + 1e-9 and np.linalg.norm(a + t * e - q) < tol * scale:
            return {"edge": [i, j], "t": min(1.0, max(0.0, t))}
    n = np.asarray(solid["normals"][int(facet)], float)
    for k in range(1, len(f) - 1):                                   # the fan from the first corner
        i, j, l_ = int(f[0]), int(f[k]), int(f[k + 1])
        A = np.column_stack([X[j] - X[i], X[l_] - X[i], n])
        w1, w2, _ = np.linalg.solve(A, q - X[i])
        if w1 >= -1e-9 and w2 >= -1e-9 and w1 + w2 <= 1 + 1e-9:
            return {"tri": [i, j, l_], "w": [float(1 - w1 - w2), float(w1), float(w2)]}
    raise ValueError(f"the point {np.round(q, 3).tolist()} is not on facet {facet} of module {solid['index']}")


def _attach_lines(case, solids):
    """The case with every support line and load line written as places on their facets (``rel``, ``lines_rel``)."""
    by = {s["index"]: s for s in solids}
    for e in case.get("supports", []):
        if e.get("line") and not e.get("rel"):
            e["rel"] = [_place_on_facet(by[int(e["module"])], e["facet"], q) for q in e["line"]]
    for L in case.get("loads", []):
        if L.get("lines") and not L.get("lines_rel"):
            L["lines_rel"] = [[_place_on_facet(by[int(m)], fi, a), _place_on_facet(by[int(m)], fi, b)]
                              for m, fi, a, b in L["lines"]]
    return case


def _solids_at(case):
    from .mesh_study import case_solids
    return case_solids(case)


def _solid_signature(solids):
    """What fixes a solid's structure: per solid its index, its facets (vertex ids), its lines and holes."""
    return [dict(index=int(s["index"]), n_X=len(s["X"]), faces=[list(map(int, f)) for f in s["faces"]],
                 cuts=[int(c["facet"]) for c in s.get("cuts") or []], holes=len(s.get("holes") or []))
            for s in solids]


# ─── the topology and the mesh at p ───────────────────────────────────────────────────────────

def _mesh(case, solids, l_e, counts=None):
    from .run import mesh_case
    return mesh_case(case, solids, l_e, counts=counts)


def _meshed_parts(m):
    """The parts the mesher meshed on their own (with a plan arrangement), in the order it meshed them."""
    return [(i, r) for i, r in m.parts.items() if "counts" in r and "host" not in r]


def topology(case):
    """Mesh the case at its own design (its "mesh_profile", "tailored" for the parametric mesh) and record what fixes the
    connectivity: dict(case, p0, l_e, element, n_layers, n_planes, solids, parts, n_nodes, hexes, hex_module, mesh, t_mesh).
    ``parts`` [{module, arrangement, counts [(a, b, n)], spokes, n_levels, n_collapsed}] is what mesh_at prescribes again;
    ``mesh`` is the base mesh itself."""
    case = copy.deepcopy(case)
    mod, solids = _solids_at(case)                                    # snaps the support lines onto their facets
    _attach_lines(case, solids)                                       # ... and writes them as places on the facets
    l_e = float(case.get("mesh_size", mod.h))
    t0 = time.perf_counter()
    m = _mesh(case, solids, l_e)
    t_mesh = time.perf_counter() - t0
    from .swept_mesh import plan_topology
    parts = []
    for i, r in _meshed_parts(m):
        parts.append(dict(module=int(i), **plan_topology(r), n_levels=len(r["levels"]), n_collapsed=int(r["n_collapsed"])))
    prof = getattr(m, "profile", {}) or {}
    return dict(case=case, p0=params_of(case), l_e=float(prof.get("l_e", l_e)), element=m.element,
                n_layers=int(prof.get("n_layers", m.n_layers)), n_planes=len(prof.get("planes", ())),
                solids=_solid_signature(solids), parts=parts, n_nodes=int(len(m.nodes)), hexes=np.asarray(m.hexes).copy(),
                hex_module=np.asarray(m.hex_module).copy(), mesh=m, t_mesh=t_mesh)


def case_at(topo, p):
    """The base case with the design parameters p (a dict of some of PARAMS, or an array of all in their order)."""
    c = copy.deepcopy(topo["case"])
    c["parameters"] = dict(c["parameters"], **_as_dict(p))
    return c


def mesh_at(case, p, topo):
    """The mesh of the design p with the topology ``topo`` forced: same plan arrangement, same interval counts, same element
    array (node for node), only the node positions move. ``case`` is the case topo was made of (its other keys are taken
    from topo); raises TopologyLost when the topology cannot be kept, with the reason."""
    if case is not None and dict(case.get("parameters", {})).keys() - set(PARAMS) - set(topo["case"]["parameters"]):
        raise ValueError("mesh_at: the case has parameters the topology was not built with")
    c = case_at(topo, p)
    try:
        mod, solids = _solids_at(c)
    except ValueError as e:
        raise TopologyLost(f"the geometry or its support lines cannot be built at p: {e}", "solid") from e
    sig = _solid_signature(solids)
    if sig != topo["solids"]:
        raise TopologyLost("the facets of the solid changed (another vertex or facet structure)", "solid")
    from .swept_mesh import PlanChanged
    counts = {int(r["module"]): dict(arrangement=r["arrangement"], counts=r["counts"], spokes=r["spokes"]) for r in topo["parts"]}
    try:
        m = _mesh(c, solids, float(c.get("mesh_size", mod.h)), counts=counts)
    except PlanChanged as e:
        raise TopologyLost(str(e), e.reason) from e
    except ValueError as e:
        raise TopologyLost(f"the mesher refused the mesh at p: {e}", "mesher") from e
    if not same_topology(m, topo):
        raise TopologyLost(f"the element array differs from the base ({len(m.nodes)} nodes, {len(m.hexes)} elements against "
                           f"{topo['n_nodes']}, {len(topo['hexes'])})", "connectivity")
    return m


def same_topology(m0, m1):
    """True when the two meshes (SweptMesh or a topology dict) have the same element array and the same node count."""
    def parts(m):
        if isinstance(m, dict):
            return m["n_nodes"], np.asarray(m["hexes"])
        return len(m.nodes), np.asarray(m.hexes)
    n0, h0 = parts(m0)
    n1, h1 = parts(m1)
    return n0 == n1 and h0.shape == h1.shape and bool(np.array_equal(h0, h1))


# ─── sensitivities and the region ───────────────────────────────────────────────────────────

def steps_of(topo, rel):
    """The difference step of every parameter: rel times its base value (rel when the value is 0)."""
    p0 = topo["p0"]
    return np.where(np.abs(p0) > 0, rel * np.abs(p0), rel)


def node_sensitivities(case, topo, rel=1e-6, check=True, params=PARAMS, coupling="none"):
    """dX/dp (n_nodes, 3, len(params)) by central differences of mesh_at with the frozen topology, step rel |p_i|.

    The mesher is not differentiable (snaps, integer choices, smoothing that accepts or refuses moves); with the topology frozen
    the integer choices are fixed and X(p) is smooth where the smoothing takes the same moves. ``check``: the derivative again
    with the step halved; change[i] = max |dX - dX_half| / max |dX| per parameter, which is small (truncation O(step^2) plus
    rounding) where X(p) is smooth. ``coupling`` "flat": c follows the flat rule (coupled), so the columns of a and gamma are the
    derivatives along the flat designs. Returns dict(params, step, dX, dX_half, change, max_abs, t_call, coupling)."""
    params = tuple(params)
    p0 = topo["p0"]
    steps = steps_of(topo, rel)
    n = topo["n_nodes"]
    dX = np.zeros((n, 3, len(params)))
    dXh = np.zeros_like(dX) if check else None
    times = []

    def nodes(p):
        t0 = time.perf_counter()
        X = np.asarray(mesh_at(case, coupled(topo, p, coupling), topo).nodes, float)
        times.append(time.perf_counter() - t0)
        return X
    for j, k in enumerate(params):
        i = PARAMS.index(k)
        d = steps[i]
        for scale, out in ((1.0, dX), (0.5, dXh)):
            if out is None:
                continue
            e = np.zeros(len(PARAMS))
            e[i] = scale * d
            out[:, :, j] = (nodes(p0 + e) - nodes(p0 - e)) / (2 * scale * d)
    max_abs = np.abs(dX).max(axis=(0, 1))
    change = (np.abs(dX - dXh).max(axis=(0, 1)) / np.maximum(max_abs, 1e-300)) if check else None
    return dict(params=params, step=steps[[PARAMS.index(k) for k in params]], dX=dX, dX_half=dXh, change=change,
                max_abs=max_abs, t_call=float(np.mean(times)), coupling=coupling)


def vertex_nodes(topo, tol=1e-9):
    """(mesh node ids, solid vertex ids) of the mesh nodes that sit on a vertex of the solid (one solid per topology)."""
    from scipy.spatial import cKDTree
    m = topo["mesh"]
    s = m.solids[0]
    d, i = cKDTree(np.asarray(m.nodes, float)).query(np.asarray(s["X"], float))
    ok = d < tol * max(1.0, float(np.ptp(np.asarray(s["X"]), axis=0).max()))
    return i[ok], np.nonzero(ok)[0]


def exact_vertex_jacobian(topo, kind=None, coupling="none"):
    """dX/dp (n_vertices, 3, 7) of the solid's vertices from the dual-number build (waterbomb/symmetric/derivatives.py),
    for a one-module case whose solid is the catalogue part (checked: the positions must agree to 1e-9 mm); ``coupling`` "flat"
    adds the chain rule of the flat rule to the columns of a and gamma."""
    from scipy.spatial import cKDTree
    from waterbomb.symmetric.derivatives import catalogue_jacobian
    from waterbomb.symmetric.inputs import module_inputs
    from waterbomb.symmetric.scan import PARAM_NAMES
    if tuple(PARAM_NAMES) != PARAMS:
        raise ValueError(f"the parameter order of waterbomb ({PARAM_NAMES}) is not {PARAMS}")
    s = topo["mesh"].solids[0]
    kw = dict(module_inputs())
    kw.update(_as_dict(topo["p0"]))
    Xc, _, dXc = catalogue_jacobian(kw, kind=kind or topo["case"].get("kind", "TMSE"))
    d, i = cKDTree(Xc).query(np.asarray(s["X"], float))
    if d.max() > 1e-9:
        raise ValueError(f"the solid is not the catalogue part (max distance {d.max():.3g} mm)")
    J = dXc[i].copy()
    if coupling == "flat":
        ca, cg = flat_chain(topo["p0"])
        ic = PARAMS.index("c")
        J[:, :, PARAMS.index("a")] += ca * J[:, :, ic]
        J[:, :, PARAMS.index("gamma")] += cg * J[:, :, ic]
    return J


def region(case, topo, ranges=(1, 2, 5, 10, 20, 30, 50), params=PARAMS, bisect=3, with_quality=True, coupling="none"):
    """For each parameter the largest change +- k % (of its base value) for which mesh_at keeps the topology.

    The scan walks out through ``ranges`` [%] on each side until the topology is lost, then halves the interval between the
    last kept and the first lost change ``bisect`` times. Returns {param: dict(kept=[-k_minus, +k_plus] in %, lost={side: (k,
    reason, message)}, sj_min (min scaled Jacobian of the kept meshes, swept_mesh.quality), points [(k, kept, sj_min)],
    t_call)}. ``coupling`` "flat": c follows the flat rule (coupled)."""
    from .swept_mesh import quality
    p0 = topo["p0"]
    out = {}
    for k in params:
        i = PARAMS.index(k)
        pts, lost, kept, times = [], {}, {}, []

        def trial(pct):
            p = p0.copy()
            p[i] = p0[i] * (1 + pct / 100.0)
            t0 = time.perf_counter()
            try:
                m = mesh_at(case, coupled(topo, p, coupling), topo)
            except TopologyLost as e:
                times.append(time.perf_counter() - t0)
                pts.append((pct, False, None))
                return False, (e.reason, str(e))
            times.append(time.perf_counter() - t0)
            sj = float(quality(m.nodes, m.hexes)["sj_min"]) if with_quality else None
            pts.append((pct, True, sj))
            return True, None
        for sign, side in ((1, "+"), (-1, "-")):
            last_ok, first_bad, why = 0.0, None, None
            for r in ranges:
                ok, w = trial(sign * r)
                if ok:
                    last_ok = r
                else:
                    first_bad, why = r, w
                    break
            if first_bad is not None:
                lo, hi = last_ok, first_bad
                for _ in range(bisect):
                    mid = 0.5 * (lo + hi)
                    ok, w = trial(sign * mid)
                    if ok:
                        lo = mid
                    else:
                        hi, why = mid, w
                last_ok, first_bad = lo, hi
                lost[side] = (first_bad, why[0], why[1])
            kept[side] = last_ok
        sj = [s for _, ok, s in pts if ok and s is not None]
        out[k] = dict(kept=[-kept["-"], kept["+"]], lost=lost, sj_min=min(sj) if sj else None,
                      points=sorted(pts, key=lambda q: q[0]), t_call=float(np.mean(times)), n_calls=len(times))
    return out


def scaled_jacobian_min(m):
    """The worst corner scaled Jacobian of the full (not collapsed) elements of a mesh (swept_mesh.quality)."""
    from .swept_mesh import quality
    return float(quality(m.nodes, m.hexes)["sj_min"])


__all__ = ["PARAMS", "COUPLINGS", "coupled", "flat_chain", "TopologyLost", "topology", "mesh_at", "same_topology", "node_sensitivities", "region", "case_at",
           "params_of", "steps_of", "vertex_nodes", "exact_vertex_jacobian", "scaled_jacobian_min"]
