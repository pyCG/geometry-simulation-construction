"""Run a case: geometry, mesh, stiffness, constraints, solution, results (steps 1 to 7).

A case is a dict (or JSON file)::

    {"name": "unit_plan_load", "kind": "TMSE",
     "parameters": {"a": 120, "b": 330, "c": 150, "e_x": 40, "e_y": 20, "gamma": 0.6, "h": 15},
     "assembly": "unit" | {"n_x": 2, "n_y": 3} | [[ref, new, quadrant, type], ...],
     "mesh_size": 15.0,
     "material": {"E": 23800, "nu": 0.2, "rho": 2.4e-6, "f_ct": 2.3},
     "supports": [{"module": 1, "facet": 0, "directions": ["x", "y", "n"]},
                  {"module": 0, "edge": [3, 7], "facet": 5, "directions": ["x", "y", "n"]}],
     "loads": [{"type": "plan_load", "q": 0.005, "facets": [[0, 12], [0, 13]]},
               {"type": "pressure", "p": 0.01, "facets": [[0, 12]]},
               {"type": "traction", "p": [0, 0, -0.01], "facets": [[0, 12]]},
               {"type": "edge_load", "q": [0, 0, -10], "edges": [[0, 3, 7]]},
               {"type": "displacement", "u": [0, 0, -1], "directions": ["z"], "facets": [[0, 12]], "edges": [], "scale": "f_ct",
                "with_self_weight": true},
               {"type": "self_weight"}]}

Units mm, N, MPa (rho in kg/mm^3, g = 9.81 m/s^2 gives N).  The nodal fields are
the displacements, the principal stresses and von Mises, and the principal strains
in permille (Gauss-point strains extrapolated like the stresses).  Every load entry is
one load case, and ``all`` is the sum of the force-controlled ones when there
are several.  A "displacement" entry imposes u on its facets and edges in the
directions given (default: the nonzero components of u); it has its own
constraint set, so it is factorised on its own (K is shared), the force the
displacement needs is read from the residual at the imposed nodes, and with
``scale = "f_ct"`` (default) the reported state is scaled by lambda_cr =
f_ct / sigma_1,max, the state where the largest principal stress reaches the
tensile strength of the material record: the linear simulation stops there.
The self-weight is a permanent action (``"self_weight": true``, the default):
every force case includes the body force, the self-weight alone is a case of
its own, ``all`` sums the force entries and the self-weight once, and an
imposed displacement is superposed on the self-weight state, u = u_G + lambda
u_ubar, with lambda_cr found on the combined stress by bisection.  With
``"self_weight": false`` only the entries ``{"type": "self_weight"}`` and the
flags ``with_self_weight`` of single entries put the body force into a case
(the older form).  Under a unilateral contact or bearing the states do not
superpose, so an imposed displacement with the self-weight (or a pretension)
is solved as one combined state at the prescribed value, without the scaling
to first cracking.

Bolted kinds (TMSEB, TMSB).  The bolts of the package are not meshed: every
bolt is two fastening points, one per plate, each coupled to the wall of its
hole (radial projector, the shank bears on the wall) and to the annulus under
the head on the free surface (axial projector, the head bears on the plate)
by a weighted least-squares rigid motion, and a Timoshenko beam of the shank
joins the two points.  The six generalised dofs of a fastening point follow the
node dofs in the unknown vector (n = 3 N + 12 n_bolts) and are eliminated like
every other slave.  With ``"tie": "contact"`` (the default of a bolted kind) the
overlap of the plates is a frictionless unilateral contact: the normal
displacement is continuous where the interface is closed, the tangential
components are free, a node in tension is released and a released node that
penetrates is closed again, iterated to a fixed active set per load case, and
the bearing of the shank on the wall is compression-only in the same loop.
Load cases are then not superposable; ``all`` is solved as one case, an
imposed displacement with self-weight as one combined state.  A ``{"type": "pretension",
"F_p": N}`` entry preloads every shank to the force F_p (a permanent action of
every force case): the initial-force pair F_0 on the two fastening points is
calibrated by one solve of the pretension alone, since the plates compress
under the heads and the shank keeps only F_0 / (1 + k_a / k_p) of an initial
force.  The material dict may carry ``E_b``, ``nu_b``, ``f_yb`` of the
bolts and ``f_c`` of the concrete for the bearing check.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import elements as el
from .constraints import (beam_stiffness, bolt_point_sets, bolt_specs, build_T, contact_specs, contact_state, displacement_rows,
                          eliminate_nodes, interface_rows, node_constraint_force, rigid_body_rank, spec_force, support_rows)
from .geometry import BOLTED, apply_lines, assembly_solids, bolt_records, bolts_json, build_module, touching_facets, resolve_instructions
from .mesh import mesh_assembly
from .material import bolt_material, homogenise_modules, smear
from .results import Case, Results

DEFAULT_MATERIAL = dict(E=23800.0, nu=0.2, rho=2.4e-6, f_ct=2.3, cls="WB1.0",
                        note="E, f_ct: calibration record seed; nu: ATENA default; rho in kg/mm^3")
G = 9.81          # m/s^2: kg/mm^3 x m/s^2 x mm^3 = N

_SUB = [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)]   # display skin: every six-node face as its four sub-triangles (mid-edge nodes included), smooth


def load_case(spec):
    if isinstance(spec, (str, Path)):
        return json.loads(Path(spec).read_text(encoding="utf-8"))
    return dict(spec)


# ─── the element of the mesh: TET10 (swept_mesh.SweptTetMesh, the default) or the swept Hex20 / Hex27 (swept_mesh.SweptMesh) ───
# Since 27 Nov 2026 there is one mesher, the swept one (user: "Remove Gmsh, we will not use it"); the case's "element" picks the
# element. The old "mesher" values stay readable: "gmsh" (the TET10 runs before 27 Nov 2026) is TET10 on the swept mesh, "swept"
# without an element is Hex20, "swept27" is Hex27. Every element call of this module goes through these.

MESHERS = ("swept", "swept27", "gmsh")
ELEMENTS = ("TET10", "HEX20", "HEX27")


def case_element(case):
    """The element of a case: "TET10", "HEX20" or "HEX27" (see MESHERS for the old "mesher" values)."""
    an_mesher = ((case.get("analysis") or {}).get("solver") or {}).get("mesher")
    mesher = case.get("mesher") or an_mesher
    if mesher is not None and mesher not in MESHERS:
        raise ValueError(f"mesher {mesher!r}: one of {', '.join(MESHERS)}")
    el_ = case.get("element")
    if el_ is None and case.get("mesh_profile") == "tailored":
        el_ = "HEX27"                                     # the tailored mesh (fesolver/tailored_mesh.py, user 28 Nov 2026: "I prefer the Hex27")
    if el_ is None:
        el_ = "HEX27" if mesher == "swept27" else "HEX20" if mesher == "swept" else "TET10"
    el_ = str(el_).upper()
    if el_ not in ELEMENTS:
        raise ValueError(f"element {el_!r}: one of {', '.join(ELEMENTS)}")
    return el_


def mesh_case(case, solids, l_e, tick=None, counts=None):
    """The swept mesh of a case's solids with its element, layers, tips, sweep, webs and tolerance; Hex20/Hex27 with their rule.
    ``counts``: None (the mesher chooses the interval counts) or {module: recorded plan topology} given again (swept_mesh.
    mesh_assembly_swept; the parametric mesh of param_mesh.py, user 28 Nov 2026: "do all points")."""
    from .swept_mesh import mesh_assembly_swept
    from .tailored_mesh import settings as mesh_settings
    el_ = case_element(case)
    ms = mesh_settings(case, l_e)                         # "mesh_profile": "tailored" derives element, tips, node planes, l_e (28 Nov 2026)
    l_e, n_layers, tips = ms["l_e"], ms["n_layers"], ms["tips"]
    if tick:
        tick(f"meshing {len(solids)} bodies with the swept mesher, {el_}, l_e = {l_e:g} mm, {n_layers} layers"
             + (f"; {ms['note']}" if ms["note"] else ""))
    from .joint_matched import joint_of, mesh_assembly_matched
    # the standard for assemblies (user, 29 Nov 2026: "the interface is node to node, and not node to surface. all meshs of the assemblies
    # should be conforming, this is the standard now"): a case of more than one body (webs not counted) without its own "joint" is meshed
    # with the conforming joint when its element can carry it (Hex27, or TET10 cut from it); "joint": "interface" keeps the per-body
    # mesh with node-to-surface rows (the old path). The key is written into the case, so the run and its record say which it was.
    if case.get("joint") is None and len([s_ for s_ in solids if s_.get("type") != "W"]) > 1 and el_ in ("HEX27", "TET10"):
        case["joint"] = "conforming"
        if tick:
            tick("an assembly: the conforming joint (the standard since 29 Nov 2026; \"joint\": \"interface\" for the per-body mesh)")
    elif case.get("joint") is None and len([s_ for s_ in solids if s_.get("type") != "W"]) > 1 and tick:
        tick(f"an assembly on {el_}: NOT conforming (the conforming joint needs Hex27 or TET10), every body meshed on its own with node-to-surface rows")
    # "joint": "matched" (fesolver/joint_matched.py, user 28 Nov 2026: "create and develop a new mesh that suits the waterbomb module"):
    # the contact facets of the bodies meshed node for node alike; without the key the mesh of before
    mesher_ = mesh_assembly_matched if joint_of(case) == "matched" else mesh_assembly_swept
    if joint_of(case) == "conforming":                    # one module plan placed into every body (fesolver/conforming_mesh.py, user 29 Nov
        from .conforming_mesh import mesh_assembly_conforming   # 2026: "i want conforming mesh all across the symmetric waterbomb")
        mesher_ = lambda *a, **k: mesh_assembly_conforming(*a, case=case, log=tick, **k)   # noqa: E731
    if case.get("hole_mesh") in ("tri", "graded") and joint_of(case) != "conforming":   # hole_mesh "tri" (user, 29 Nov 2026: "you can
        raise ValueError("hole_mesh 'tri' is built on the conforming joint: set \"joint\": \"conforming\"")   # do an hexa dominated mesh")
    if counts is not None and joint_of(case) == "matched":  # "conforming": the recorded module plan and bodies (conforming_topology)
        raise ValueError("mesh_case: recorded interval counts are not supported with \"joint\": \"matched\"")
    band = int(case.get("mid_band", 0) or 0)              # the mid-span band (user, 29 Nov 2026: "symmetric and a bit more structured in
    if band and mesher_ is not mesh_assembly_swept:       # the middle"; swept_mesh._band_segments), the swept mesher of every body only
        raise ValueError("mid_band: only with the swept mesher of every body on its own (no \"joint\": \"matched\"/\"conforming\")")
    # the triangle plan (plan_mesh "tri", default of the tailored TET10; user, 29 Nov 2026: "the parametrized mesh should look like similar
    # the tetmesh from gmesh"): the conforming joint builds it into its module plan; bodies meshed on their own get their own plan here
    from .conforming_mesh import body_plan_tri, plan_mesh_of
    plan_tri_pre = None
    if plan_mesh_of(case, el_) == "tri" and joint_of(case) != "conforming":
        if mesher_ is not mesh_assembly_swept or band or counts is not None:
            raise ValueError("plan_mesh 'tri' without the conforming joint: only the swept mesher of every body (no matched joint, band, recorded counts)")
        plan_tri_pre = body_plan_tri(solids, l_e, tol=mesh_tol(case), log=tick)
    mesh = mesher_(solids, l_e, n_layers=n_layers, planes=ms["planes"], hole_size=case.get("hole_size"),
                   webs=case.get("web_mesh", "conforming"), sweep=case.get("sweep", "vertical"), tips=tips,
                   tol=mesh_tol(case), element=el_, **({} if counts is None else dict(counts=counts)), **({"mid_band": band} if band else {}),
                   **({} if plan_tri_pre is None else dict(prescribed=plan_tri_pre)))
    if plan_tri_pre is not None:
        mesh.plan_mesh = "tri"
    mesh.profile = dict(ms, l_e=l_e)
    if el_ != "TET10":
        mesh.n_gauss = int(case.get("n_gauss", 3 if el_ == "HEX27" else 2))
        if el_ == "HEX27" and mesh.n_gauss < 3:
            raise ValueError(f"HEX27 requires n_gauss >= 3 (got {mesh.n_gauss})")
        if mesh.n_gauss not in (2, 3):
            raise ValueError(f"n_gauss {mesh.n_gauss}: 2 (Hex20R, the default) or 3 (full)")
    return mesh


def is_hex(mesh):
    """True for the swept Hex20 or Hex27 mesh (its ``element`` is "HEX20" or "HEX27"), False for the Gmsh TET10 mesh."""
    return getattr(mesh, "element", "TET10") in ("HEX20", "HEX27")


def _hex_mod(mesh):
    if getattr(mesh, "element", "TET10") == "HEX27":
        from . import hex27 as hx
    else:
        from . import hex20 as hx
    return hx


def elements_of(mesh):
    return mesh.hexes if is_hex(mesh) else mesh.tets


def element_module(mesh):
    return mesh.hex_module if is_hex(mesh) else mesh.tet_module


def element_name(mesh):
    """The element as the logs and the explorer name it: "TET10", "Hex20R (2x2x2)", "Hex20 (3x3x3)" or "Hex27 (3x3x3)"."""
    if not is_hex(mesh):
        return "TET10"
    if getattr(mesh, "element", "HEX20") == "HEX27":
        n = int(getattr(mesh, "n_gauss", 3))
        return f"Hex27 ({n}x{n}x{n})"
    n = int(getattr(mesh, "n_gauss", 2))
    return f"Hex20R ({n}x{n}x{n})" if n == 2 else f"Hex20 ({n}x{n}x{n})"


def mesh_stiffness(mesh, E, nu):
    """Global stiffness of the mesh's elements; Hex20/Hex27 with the rule ``mesh.n_gauss``."""
    if is_hex(mesh):
        hx = _hex_mod(mesh)
        default_g = 3 if getattr(mesh, "element", "HEX20") == "HEX27" else 2
        return hx.stiffness(mesh.nodes, mesh.hexes, E, nu, n_gauss=int(getattr(mesh, "n_gauss", default_g)))
    return el.stiffness(mesh.nodes, mesh.tets, E, nu)


def nodal_sig_eps(mesh, u, E_e, nu):
    """Nodal stresses and strains (N, 6) of the displacement u (3N,): TET10 from its four Gauss points extrapolated
    linearly to the corners (elements.nodal_stresses); Hex20/Hex27 from the Gauss points of its rule extrapolated by
    the Lagrange interpolant (hex20/hex27.nodal_from_gauss)."""
    if is_hex(mesh):
        hx = _hex_mod(mesh)
        default_g = 3 if getattr(mesh, "element", "HEX20") == "HEX27" else 2
        n = int(getattr(mesh, "n_gauss", default_g))
        eps_g = hx.gauss_strain(mesh.nodes, mesh.hexes, u, n)
        D = el.D_iso(1.0, nu)
        sig_g = np.broadcast_to(np.asarray(E_e, float), (len(mesh.hexes),))[:, None, None] * np.einsum("kl,tgl->tgk", D, eps_g)
        return hx.nodal_from_gauss(mesh.nodes, mesh.hexes, sig_g, n), hx.nodal_from_gauss(mesh.nodes, mesh.hexes, eps_g, n)
    sig = el.nodal_stresses(mesh.nodes, mesh.tets, el.gauss_stresses(mesh.nodes, mesh.tets, u, E_e, nu))
    eps = el.nodal_stresses(mesh.nodes, mesh.tets, el.gauss_strains(mesh.nodes, mesh.tets, u))
    return sig, eps


def step_wall_rows(mesh):
    """The step-wall ties of a swept mesh (the slits of TMS / TMSE: a side face whose column is shorter than its neighbour's is
    written by the neighbour's quad8 faces, or their tri6 halves on the TET10 of the swept mesh) as rows {slave dof: {master dof: w}},
    once per mesh; {} when the mesh has none."""
    if not getattr(mesh, "ties", None):
        return {}
    if "step_rows" not in mesh.__dict__:
        from .swept_mesh import tie_constraints, tie_rows_by_dof
        mesh.step_rows = tie_rows_by_dof(tie_constraints(mesh.nodes, mesh.ties))
    return mesh.step_rows


def check_swept_case(case, kind, bolts, tie, pairs, nonlinear=False):
    """The features of a case the swept Hex20 path does not carry yet: a clear error instead of a silent omission. Since 21 Nov 2026
    the nonlinear run (``nonlinear``, fesolver.nlrun) carries the bolts (O-grid holes, the fastening sets of the hole walls and the
    head circles) and the one-sided interfaces on Hex20 through the triangle view of its surface (SweptMesh.facet_tris); the linear
    run still refuses them (its constraint form of the contact is not checked on Hex20), and the mortar tie stays TET10."""
    if not nonlinear:
        if bolts:
            raise ValueError(f"mesher 'swept' (Hex20): the {len(bolts)} bolts of kind {kind} (fastening points on the hole walls) are not "
                             "supported in the linear run on the swept Hex20 mesh yet; use the mesher 'gmsh' (TET10) or a nonlinear run")
        if has_contact(tie):
            raise ValueError("mesher 'swept' (Hex20): the unilateral contact interface is not supported in the linear run on the swept Hex20 "
                             "mesh yet; use a bonded tie (nts), the mesher 'gmsh' (TET10) or a nonlinear run")
    modes = set(tie.values()) if isinstance(tie, dict) else {tie}
    if pairs and modes - {"nts", "contact"}:
        raise ValueError(f"mesher 'swept' (Hex20): the interface tie {sorted(modes - {'nts', 'contact'})} is not supported on the swept Hex20 mesh "
                         "yet, only the node-to-surface tie 'nts' and the one-sided interface 'contact'; or use the mesher 'gmsh' (TET10)")


def mesh_info(m, case, l_e, seconds, by_index):
    """(skin, facts) of a mesh for the pages (setup page, mesh study): the skin they draw and the counts, quality and time."""
    import numpy as np
    q = dict(getattr(m, "quality", {}) or {})
    common = dict(l_e=l_e, nodes=int(len(m.nodes)), dofs=int(m.n_dofs), layers=int(getattr(m, "n_layers", case.get("layers", 2))), seconds=seconds,
                  sj_min=float(q.get("sj_min", float("nan"))), sj_mean=float(q.get("sj_mean", float("nan"))), n_collapsed=int(q.get("n_collapsed", 0)),
                  web_mesh=m.webs if m.conforming else None, sweep=m.sweep, tips=getattr(m, "tips", "split"),
                  sweeps={str(k): v for k, v in getattr(m, "sweeps", {}).items()},
                  profile=(getattr(m, "profile", {}) or {}).get("profile", "default"), l_e_mesh=float((getattr(m, "profile", {}) or {}).get("l_e", l_e)),
                  mid_band=int(case.get("mid_band", 0) or 0))
    if is_hex(m):
        from .swept_mesh import skin_of_swept
        sk = skin_of_swept(m)
        shared = int(sum(len(np.intersect1d(*(np.unique(m.hexes[m.hex_module == k]) for k in pr))) for pr in m.conforming))
        return sk, dict(common, element=m.element, elements=int(len(m.hexes)), surface_faces=sk["n_faces"], web_shared_nodes=shared)
    sk = skin_of(m, by_index)
    shared = int(sum(len(np.intersect1d(*(np.unique(m.tets[m.tet_module == k]) for k in pr))) for pr in m.conforming))
    return sk, dict(common, element="TET10", tets=int(len(m.tets)), elements=int(len(m.tets)), surface_faces=int(len(sk["tris"]) // 4),
                    tet_vol_min=float(q.get("tet_vol_min", float("nan"))), web_shared_nodes=shared)


def mesh_tol(case):
    """The geometric tolerance of the swept mesher [mm]: case "mesh_tol", else 0.05 for the tested stacking (real_assembly: the
    pieces of the package lattice agree to about 0.05 mm, at 1e-3 the plan overlay has sliver cells) and 1e-3 otherwise. The quarter
    of a module (``module_quarter``) had 0.05 until 26 Nov 2026 because its piece was turned by the fold angle (0.027 mm off the
    module); since real_assembly._unplace (27 Nov 2026) it lies on the module to 1e-13 mm and meshes the same at 1e-3."""
    return float(case.get("mesh_tol", 0.05 if case.get("real") else 1e-3))


def _facets(entry, by_index, mesh):
    """Triangles (TET10: six-node, Hex20: the quad8 faces) and the solid normal per facet of a load entry."""
    out = []
    faces = mesh.facet_quads if is_hex(mesh) else mesh.facet_tris
    for m, fi in entry["facets"]:
        out.append((faces[(int(m), int(fi))], by_index[int(m)]["normals"][int(fi)]))
    return out


def n_total_dofs(mesh, bolts):
    """Node dofs plus six generalised dofs per fastening point, two per bolt."""
    return mesh.n_dofs + 12 * len(bolts or [])


def q_base(mesh, bolt_index, side):
    """First generalised dof of the fastening point ``side`` (0 = reference plate, 1 = placed plate) of a bolt."""
    return mesh.n_dofs + 12 * int(bolt_index) + 6 * int(side)


def load_vector(entry, mesh, by_index, rho, bolts=None):
    """Load vector of one entry; ``rho`` scalar or one density per element (self-weight).
    A pretension entry puts +F_p and -F_p on the axial dofs of the two fastening
    points of every bolt (the shank then carries k_a Delta + F_p)."""
    nodes, f = mesh.nodes, np.zeros(n_total_dofs(mesh, bolts))
    kind = entry["type"]
    if kind == "displacement":                        # an imposed displacement adds no nodal force: it enters through g
        return f
    if kind == "pretension":
        F0 = float(entry.get("F_0", entry["F_p"]))     # the initial-force pair; F_0 is calibrated so that the shank force reaches F_p
        for b in bolts or []:
            f[q_base(mesh, b["index"], 0) + 2] += F0
            f[q_base(mesh, b["index"], 1) + 2] -= F0
        return f
    if kind == "self_weight":
        rho_e = np.broadcast_to(np.asarray(rho, dtype=float), (len(elements_of(mesh)),))
        b = np.column_stack([np.zeros_like(rho_e), np.zeros_like(rho_e), -rho_e * G])
        if is_hex(mesh):
            hx = _hex_mod(mesh)
            f[:mesh.n_dofs] = hx.body_force(nodes, mesh.hexes, b)
        else:
            f[:mesh.n_dofs] = el.body_force(nodes, mesh.tets, b)
        return f
    if kind == "edge_load":
        q = np.asarray(entry["q"], dtype=float)
        q = q if q.ndim else np.array([0.0, 0.0, -float(q)])
        for m, a, b in entry.get("edges", []):
            el.edge_load(nodes, mesh.edge_segs[(int(m), min(a, b), max(a, b))], q, f)
        for m, fi, a, b in entry.get("lines", []):
            el.edge_load(nodes, mesh.edge_segs[mesh.line_key(int(m), int(fi), a, b)], q, f)
        return f
    for tris, n in _facets(entry, by_index, mesh):
        if kind == "plan_load":
            p = np.array([0.0, 0.0, -float(entry["q"]) * abs(n[2])])
        elif kind == "pressure":
            p = -float(entry["p"]) * n
        elif kind == "traction":
            p = np.asarray(entry["p"], dtype=float)
        else:
            raise ValueError(f"unknown load type {kind!r}")
        if is_hex(mesh):
            hx = _hex_mod(mesh)
            hx.surface_traction(nodes, tris, p, f)
        else:
            el.facet_traction(nodes, tris, p, f)
    return f


def skin_of(mesh, by_index):
    """Display skin of the FE mesh: surface nodes only, the four sub-triangles of
    every six-node face in the outward winding of its facet (so that the mid-edge
    nodes carry their own values and the deformed shape is drawn to second order),
    the polygon edges as segments."""
    tris, tags = [], []
    for (m, fi), t6 in mesh.facet_tris.items():
        t6 = t6.copy()
        if fi < len(by_index[m]["faces"]):                              # a hole wall (fi beyond the faces) is wound outward already
            n = by_index[m]["normals"][fi]
            X = mesh.nodes[t6[:, :3]]
            flip = np.einsum("ti,i->t", np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), n) < 0
            t6[flip] = t6[flip][:, [0, 2, 1, 5, 4, 3]]
        for a, b, c in _SUB:
            tris.append(np.stack([t6[:, a], t6[:, b], t6[:, c]], axis=1))
            tags.append(np.repeat([[m, fi]], len(t6), axis=0))
    tris, tags = np.vstack(tris), np.vstack(tags)
    edges = np.vstack([s[:, [0, 1]] for s in mesh.edge_segs.values()])
    melist, metags = [], []                                             # the element edges: corner to mid-edge node to corner of every face
    for (m, fi), t6 in mesh.facet_tris.items():
        for a, b in ((0, 3), (3, 1), (1, 4), (4, 2), (2, 5), (5, 0)):
            melist.append(np.stack([t6[:, a], t6[:, b]], axis=1)); metags.append(np.repeat([[m, fi]], len(t6), axis=0))
    mesh_edges, metags = np.vstack(melist), np.vstack(metags)
    mesh_edges, keep = np.unique(np.sort(mesh_edges, axis=1), axis=0, return_index=True)
    metags = metags[keep]
    used = np.unique(np.concatenate([tris.ravel(), edges.ravel()]))
    new = -np.ones(len(mesh.nodes), dtype=int)
    new[used] = np.arange(len(used))
    return dict(index=used, nodes=mesh.nodes[used], node_module=mesh.node_module[used], tris=new[tris],
                tri_module=tags[:, 0], tri_facet=tags[:, 1], edges=np.unique(np.sort(new[edges], axis=1), axis=0),
                mesh_edges=new[mesh_edges], mesh_edge_module=metags[:, 0], mesh_edge_facet=metags[:, 1])


def skin_of_any(mesh, by_index):
    """The display skin of either mesh: ``skin_of`` for TET10; for the swept Hex20 mesh ``swept_mesh.skin_of_swept`` (every
    quad8 face as six triangles through its mid-edge nodes, the quad element edges as mesh_edges) plus the polygon edges."""
    if not is_hex(mesh):
        return skin_of(mesh, by_index)
    from .swept_mesh import skin_of_swept
    sk = skin_of_swept(mesh)
    new = -np.ones(len(mesh.nodes), dtype=int)
    new[sk["index"]] = np.arange(len(sk["index"]))
    edges = np.vstack([s[:, [0, 1]] for s in mesh.edge_segs.values()])
    sk["edges"] = np.unique(np.sort(new[edges], axis=1), axis=0)
    return sk


def prepare_bolts(mesh, bolts, bolt_mat):
    """Node sets of every fastening point and the shank stiffness of every bolt
    (once per mesh): ``b["sets"][module]``, ``b["Kb"], b["props"]`` and the bolt material."""
    for b in bolts or []:
        b["sets"] = {m: bolt_point_sets(mesh, b, m) for m in (b["ref"], b["new"])}
        L = float(np.linalg.norm(b["sets"][b["new"]]["x_P"] - b["sets"][b["ref"]]["x_P"]))
        b["Kb"], b["props"] = beam_stiffness(bolt_mat["E_b"], bolt_mat["nu_b"], b["r_b"], L)
        b["mat"] = dict(bolt_mat)
    return bolts


def bolt_mat_of(b):
    return b.get("mat") or dict(E_b=210000.0, nu_b=0.3, f_yb=640.0)


def anchor_springs(sets, u):
    """The two anchor nodes of a fastening point for its centring springs, the wall
    nodes nearest to the two ends of the hole on the axis, with the weights
    ``c = (d_f, r_f x d_f)`` of the section's displacement along e_1 and e_2 at the
    node (as in ``bolt_specs``) and the two global directions.  Returns
    [(node, c_1, c_2, e_1, e_2), ...]."""
    from .constraints import _bolt_frame
    e1, e2, n = _bolt_frame(u)
    R = np.column_stack([e1, e2, n])
    X = sets["X"]; w = sets["wall"]
    z = (X[w] - sets["x_P"]) @ n
    out = []
    for a in (int(w[np.argmin(z)]), int(w[np.argmax(z)])):
        r_f = R.T @ (X[a] - sets["x_P"])
        cs = []
        for e in (e1, e2):
            d_f = R.T @ e
            c = np.concatenate([d_f, np.cross(r_f, d_f)])[:5]
            cs.append(c)
        out.append((a, cs[0], cs[1], e1, e2))
    return out


def bolt_stiffness(mesh, bolts):
    """The linear members of the bolts on all dofs (n x n, n = 3 N + 12 n_bolts): the Timoshenko beam of every shank between
    its two fastening points, and the centring springs."""
    n_total = n_total_dofs(mesh, bolts)
    rows_b, cols_b, vals_b = [], [], []
    for b in bolts:
        q = np.concatenate([np.arange(q_base(mesh, b["index"], 0), q_base(mesh, b["index"], 0) + 6),
                            np.arange(q_base(mesh, b["index"], 1), q_base(mesh, b["index"], 1) + 6)])
        ii, jj = np.meshgrid(q, q, indexing="ij")
        rows_b.append(ii.ravel()); cols_b.append(jj.ravel()); vals_b.append(b["Kb"].ravel())
    for b in bolts:                                           # the centring springs: a section whose wall bears nowhere (a shank pulled straight out)
        k_reg = 1e-7 * bolt_mat_of(b)["E_b"] * b["props"]["A"] / b["props"]["L"]   # follows its plate through two anchor nodes at the ends of the wall,
        for side, m in ((0, b["ref"]), (1, b["new"])):          # in both in-plane directions, with 1e-7 of the shank's axial stiffness: internal
            base = q_base(mesh, b["index"], side)              # forces only (no spring to ground), negligible next to any bearing
            for a_node, c1, c2, e1g, e2g in anchor_springs(b["sets"][m], b["u"]):
                for c, eg in ((c1, e1g), (c2, e2g)):
                    qi = np.arange(base, base + 5); ni = np.array([3 * a_node + k for k in range(3)])
                    # energy 1/2 k (c . q - e . u_a)^2 -> k [c; -e][c; -e]^T on (q, u_a)
                    v = np.concatenate([c, -eg]); idx = np.concatenate([qi, ni])
                    ii, jj = np.meshgrid(idx, idx, indexing="ij")
                    rows_b.append(ii.ravel()); cols_b.append(jj.ravel()); vals_b.append(k_reg * np.outer(v, v).ravel())
    return sp.coo_matrix((np.concatenate(vals_b), (np.concatenate(rows_b), np.concatenate(cols_b))), shape=(n_total, n_total))


def pair_mode(tie, pair):
    """The interface of a touching pair (i, fi, j, fj): ``tie`` is one mode for every pair ("nts", "mortar", "contact"), or a
    dict {"i-j": mode, "default": mode} with i < j the modules, as the tested stacking needs (fesolver.real_assembly: the pads
    bonded to the lower pieces and the webs to their pieces, the corner modules in contact on the pads)."""
    if isinstance(tie, dict):
        return tie.get("%d-%d" % tuple(sorted((int(pair[0]), int(pair[2])))), tie.get("default", "nts"))
    return tie


def has_contact(tie):
    return tie == "contact" or (isinstance(tie, dict) and "contact" in tie.values())


def assemble_and_factor(mesh, by_index, pairs, supports, mat, log=print, t0=None, tie="nts", progress=None, solver="auto", E=None,
                        K=None, prescribed=None, bolts=None, state=None, bearing="unilateral", penalty=False, factor=True, hinge_rows=False):
    """Stiffness, constraint rows (supports first, then an imposed displacement,
    then the ties or the contact of every touching pair, then the couplings of the
    fastening points), null-space matrix T, mechanism and rigid-body checks and
    the factorisation of K_r = T^T K T.  ``K`` reuses an assembled stiffness
    matrix (the shank beams included), ``prescribed`` is a displacement entry whose
    nodes are eliminated with their imposed values (the system then carries the
    particular solution g), ``bolts`` the prepared bolt records and ``state`` the
    active set {"contact": {pair: released slave nodes}, "bearing": {(bolt, module):
    released wall nodes}}.  ``penalty`` leaves the unilateral constraints (the contact
    of the pairs under ``tie = "contact"``, the bearing under ``bearing = "unilateral"``)
    out of T: a nonlinear run carries them as one-sided springs (fesolver.nlrun), their
    data stays in contact_info and bolt_info.  ``factor=False`` stops after the
    constraints, without K, K_r and its factorisation.  Returns a dict with K, T, lu, Kr,
    keep, slaves, Wf, fixed, g, support_nodes, imposed_nodes, n_tie, contact_info,
    bolt_info.  ``hinge_rows`` True: a support with "hinge" gives no rows (fesolver.nlrun puts its hinged plate in, one-sided
    springs); it still counts in the mechanism and rigid-body checks."""
    t0 = time.time() if t0 is None else t0
    tick = progress or (lambda pct, msg: None)
    bolts = bolts or []
    state = state or {}
    n_total = n_total_dofs(mesh, bolts)
    if K is None and factor:
        tick(12, "assembling the stiffness matrix")
        K = mesh_stiffness(mesh, mat["E"] if E is None else E, mat["nu"])
        if bolts:
            K = (sp.block_diag([K, sp.csr_matrix((12 * len(bolts), 12 * len(bolts)))]) + bolt_stiffness(mesh, bolts)).tocsr()
        log(f"[{time.time() - t0:5.1f}s] stiffness assembled, nnz {K.nnz}" + (f", {len(bolts)} shank beams" if bolts else ""))
    tick(25, f"constraints: supports{', the imposed displacement' if prescribed is not None else ''} and {len(pairs)} "
             f"{'contact' if tie == 'contact' else 'bonded'} interfaces ({tie})" + (f", {len(bolts)} bolts" if bolts else ""))
    rows, support_nodes = {}, []
    for s in supports:
        if hinge_rows and s.get("hinge"):
            continue
        r, nodes = support_rows(mesh, by_index, s)
        rows.update(r)
        support_nodes.append(nodes)
    support_nodes = np.unique(np.concatenate(support_nodes)) if support_nodes else np.array([], dtype=int)
    values, imposed_nodes, imposed_items, imposed_basis, n_clash = {}, np.array([], dtype=int), [], {}, 0
    if prescribed is not None:
        r, c, imposed_nodes, imposed_items, imposed_basis = displacement_rows(mesh, by_index, prescribed)
        for d, w in r.items():
            if d in rows:                              # a dof a support fixes keeps the support, no imposed value there
                n_clash += 1
                continue
            rows[d] = w
            values[d] = c[d]
        log(f"[{time.time() - t0:5.1f}s] imposed displacement {prescribed['u']} on {len(imposed_nodes)} nodes"
            + (f", {n_clash} dofs already fixed by a support" if n_clash else ""))
    n_tie = n_skipped = 0
    for d, w in step_wall_rows(mesh).items():          # Hex20: the step walls of the slits, internal to a module (none on TET10)
        if d in rows:
            n_skipped += 1
            continue
        rows[d] = w
        n_tie += 1
    contact_info = {}
    taken = set(rows)                                  # the dofs supports and imposed displacements own
    specs = []
    cache = mesh.__dict__.setdefault("spec_cache", {})          # the scalar constraints of every pair and fastening point, once per mesh
    for info in cache.values():                                   # a released spec must not keep the row data of an earlier pass
        for spec_ in info["nodes"]:
            spec_.pop("slaves", None); spec_.pop("lam_w", None)
    skipped_walls = []
    missing_pairs = []                                  # touching pairs on a facet the swept mesh has no faces for
    for pair in pairs:
        faces_of = mesh.facet_quads if is_hex(mesh) else mesh.facet_tris
        if (int(pair[0]), int(pair[1])) not in faces_of or (int(pair[2]), int(pair[3])) not in faces_of:
            # a facet with no faces on the swept mesh: a step wall of the slits (TMS / TMSE), tied inside its module (swept_mesh ties);
            # the neighbour's facet against it is left free and counted (27 Nov 2026: 4 walls of 74 mm2 in the WB1.0 TMSE unit)
            missing_pairs.append(tuple(int(v) for v in pair))
            continue
        if pair_mode(tie, pair) == "contact":
            if is_hex(mesh) and any((int(pair[k]), int(pair[k + 1])) not in mesh.facet_tris for k in (0, 2)):
                skipped_walls.append(tuple(int(v) for v in pair))     # a slit-end wall of the swept mesh: all its faces are step-wall faces,
                continue                                              # it has no boundary faces and gets no interface rows (a few mm2)
            if ("contact", tuple(pair)) not in cache:
                cache[("contact", tuple(pair))] = contact_specs(mesh, by_index, pair)[1]
            info = cache[("contact", tuple(pair))]
            rel = state.get("contact", {}).get(tuple(pair)) or set()
            spc = [] if penalty else [sp for sp in info["nodes"] if sp["node"] not in rel]
            contact_info[tuple(pair)] = info
            specs += spc
            n_tie += len(spc)
        else:
            if is_hex(mesh):
                if pair_mode(tie, pair) != "nts":
                    raise ValueError(f"the interface tie {pair_mode(tie, pair)!r} is not supported on the swept Hex20 mesh, only 'nts'")
                from .swept_mesh import quad_tie_rows
                r, info = quad_tie_rows(mesh, by_index, pair)
            elif frozenset((int(pair[0]), int(pair[2]))) in (getattr(mesh, "conforming", None) or ()):
                r, info = {}, dict(slave_nodes=0, misses=0, pair=tuple(pair), conforming=True)   # a web meshed with its module: shared nodes
            else:
                r, info = interface_rows(mesh, by_index, pair, pair_mode(tie, pair))
            for d, w in r.items():
                if d in rows:                          # dof already fixed by a support or tied by another interface
                    n_skipped += 1
                    continue
                rows[d] = w
                n_tie += 1
    bolt_info = []
    n_bolt_rows = 0
    for b in bolts:
        for side, m in ((0, b["ref"]), (1, b["new"])):
            base = q_base(mesh, b["index"], side)
            rel = state.get("bearing", {}).get((b["index"], m)) or set()
            if ("bolt", b["index"], m) not in cache:
                cache[("bolt", b["index"], m)] = bolt_specs(b["sets"][m], b["u"], base, side)[1]
            info = cache[("bolt", b["index"], m)]
            spc = [] if (penalty and bearing == "unilateral") else [sp for sp in info["nodes"] if sp["node"] not in rel]
            specs += spc
            n_bolt_rows += len(spc)
            rows[info["torsion"]] = {}                 # the rotation about the axis: no constraint sees it, fixed
            bolt_info.append(dict(bolt=b["index"], module=m, side=side, base=base, info=info, sets=b["sets"][m]))
    if specs:
        node_rows = eliminate_nodes(specs, taken)      # contact and bearing constraints of one node eliminated together
        n_skipped += sum(1 for d in node_rows if d in rows)
        rows.update({d: w for d, w in node_rows.items() if d not in rows})
    if skipped_walls:
        log(f"[{time.time() - t0:5.1f}s] {len(skipped_walls)} interface pairs on slit-end walls without boundary faces on the swept mesh: no rows")
    T, keep, slaves, Wf, g = build_T(n_total, rows, values)
    fixed_dofs = build_T.fixed
    n_rel = sum(len(v) for v in state.get("contact", {}).values()), sum(len(v) for v in state.get("bearing", {}).values())
    log(f"[{time.time() - t0:5.1f}s] constraints ({tie}): {len(support_nodes)} support nodes, {n_tie} {'contact' if tie == 'contact' else 'tie'} rows "
        f"({n_skipped} dropped at cross points), {len(keep)} retained of {n_total} dofs"
        + (f"; {len(bolt_info)} fastening points, {n_bolt_rows} bearing rows" if bolts else "") + (f"; released: {n_rel[0]} contact nodes, {n_rel[1]} bearing nodes" if any(n_rel) else ""))
    supported = {int(s["module"]) for s in supports} | {int(it["module"]) for it in imposed_items}
    adj = {m: set() for m in by_index}
    for i, _, j, _ in pairs:
        adj[i].add(j); adj[j].add(i)
    for b in bolts:
        adj[b["ref"]].add(b["new"]); adj[b["new"]].add(b["ref"])
    reach, stack = set(supported), list(supported)
    while stack:
        for nb in adj[stack.pop()]:
            if nb not in reach:
                reach.add(nb); stack.append(nb)
    loose = sorted(set(adj) - reach)
    if loose:
        raise ValueError(f"modules {loose} are connected to no support (mechanism)")
    rank, free = rigid_body_rank(mesh, by_index, list(supports) + imposed_items)   # a single supported line leaves the rotation about itself
    if rank < 6:
        raise ValueError(f"the supports leave {6 - rank} rigid-body motion{'s' if 6 - rank > 1 else ''} of the assembly free "
                         f"({'; '.join(free)}): a single supported line leaves the rotation about itself and a vertical "
                         f"facet alone in x, y, n leaves u_z, add a support that blocks it")
    if not factor:
        return dict(K=K, T=T, lu=None, Kr=None, keep=keep, slaves=slaves, Wf=Wf, fixed=fixed_dofs, g=g, support_nodes=support_nodes,
                    imposed_nodes=imposed_nodes, imposed_basis=imposed_basis, n_tie=n_tie, sym=0.0, contact_info=contact_info,
                    bolt_info=bolt_info, state=state, n_total=n_total, bearing=bearing)
    Kr = (T.T @ K @ T).tocsr()
    sym = float(abs(Kr - Kr.T).max() / max(abs(Kr).max(), 1e-300))     # symmetry defect of the reduced matrix, rounding level
    lu = make_solver(Kr, mesh.nodes, keep, solver, tick)
    log(f"[{time.time() - t0:5.1f}s] supports block all six rigid-body motions; {lu.kind} solver ready for K_r ({Kr.shape[0]} dofs, nnz {Kr.nnz}, "
        f"symmetry defect {sym:.1e}); {getattr(build_T, 'dropped_cycles', 0)} cyclic constraints dropped")
    return dict(K=K, T=T, lu=lu, Kr=Kr, keep=keep, slaves=slaves, Wf=Wf, fixed=fixed_dofs, g=g, support_nodes=support_nodes,
                imposed_nodes=imposed_nodes, imposed_basis=imposed_basis, n_tie=n_tie, sym=sym, contact_info=contact_info,
                bolt_info=bolt_info, state=state, n_total=n_total, bearing=bearing)


# ─── the active set of a unilateral contact and of the compression-only bearing ───────────────────────────

def _bearing_state(bi, u, r):
    """Per coupled node of a fastening point: for a node with a row, lambda (the
    force the shank or head exerts on it along its direction, positive = bearing);
    for a released node, the overlap of the shank or head into the node (positive =
    penetration).  ``r = K u - f`` is the full residual."""
    base, nodes = bi["base"], bi["info"]["nodes"]
    q = u[base:base + 5]
    out = {}
    for d in nodes:
        node, dvec = d["node"], d["d"]
        if "slaves" in d:
            out[node] = dict(active=True, kind=d["kind"], lam=spec_force(d, r), area=d["area"])
        else:
            shank = float(d["c"] @ q)                               # the shank's displacement along d at this node
            out[node] = dict(active=False, kind=d["kind"], pen=float(shank - u[3 * node:3 * node + 3] @ dvec), area=d["area"])
    return out


MAX_FLIPS = 12          #: state changes of one node within a case before it is left as it is (stops a genuine two-cycle)
ACTIVE_TOL = 1e-3       #: the active set counts as settled when every tensile multiplier, pulled bearing node, penetration and overlap left is below this fraction of the largest compression, bearing or displacement of the pass


def kkt_violations(sysm, u, f, state, tie):
    """The conditions of the settled active set checked on the solution: closed contact
    nodes in tension, open ones that penetrate, bearing nodes pulled, released ones
    overlapped, counted with the tolerances of ``update_active_set``, and their largest
    magnitudes relative to the scale of the pass (``rel``: the largest tensile multiplier
    over the largest compressive one, the largest penetration over the largest
    displacement, and the same for the bearing).  All counts are zero when the active
    set is the solution of the complementarity problem, and ``within`` is the largest
    relative magnitude left, the measure the stop of ``solve_active`` reads."""
    r = sysm["K"] @ u - f
    u_max = max(float(np.abs(u).max()) if len(u) else 0.0, 1e-30)
    tol_g = 1e-8 * u_max
    out = dict(contact_tension=0, contact_penetration=0, bearing_pulled=0, bearing_overlap=0)
    rel = dict(contact_tension=0.0, contact_penetration=0.0, bearing_pulled=0.0, bearing_overlap=0.0)
    if has_contact(tie) and sysm["contact_info"]:
        states = {pair: contact_state(info, u, r) for pair, info in sysm["contact_info"].items()}
        scale = max([abs(d["lam"]) for st in states.values() for d in st] + [1e-30])
        tol_f = 1e-6 * scale
        for pair, st in states.items():
            opened = state.get("contact", {}).get(pair, set())
            for d in st:
                if d["P"] in opened:
                    out["contact_penetration"] += int(d["gap"] > tol_g)
                    rel["contact_penetration"] = max(rel["contact_penetration"], d["gap"] / u_max)
                else:
                    out["contact_tension"] += int(d["lam"] > tol_f)
                    rel["contact_tension"] = max(rel["contact_tension"], d["lam"] / scale)
    if sysm["bolt_info"] and sysm.get("bearing", "unilateral") == "unilateral":
        bs = {(bi["bolt"], bi["module"]): _bearing_state(bi, u, r) for bi in sysm["bolt_info"]}
        scale = max([abs(d["lam"]) for st in bs.values() for d in st.values() if d["active"]] + [1e-30])
        tol_f = 1e-6 * scale
        for st in bs.values():
            for d in st.values():
                if d["active"]:
                    out["bearing_pulled"] += int(d["lam"] < -tol_f)
                    rel["bearing_pulled"] = max(rel["bearing_pulled"], -d["lam"] / scale)
                else:
                    out["bearing_overlap"] += int(d["pen"] > tol_g)
                    rel["bearing_overlap"] = max(rel["bearing_overlap"], d["pen"] / u_max)
    out["total"] = sum(out.values())
    out["rel"] = {k: float(v) for k, v in rel.items()}
    out["within"] = float(max(rel.values()))
    return out


def update_active_set(sysm, u, f, state, tie, log=print):
    """One pass of the active set: contact nodes in tension are released, released
    nodes that penetrate are closed; wall nodes the shank pulls are released,
    released ones the shank overlaps are closed.  Returns the number of changes."""
    r = sysm["K"] @ u - f
    changes = 0
    u_max = float(np.abs(u[:len(u)]).max()) if len(u) else 1.0
    tol_g = 1e-8 * max(u_max, 1e-30)
    if has_contact(tie) and sysm["contact_info"]:
        states = {pair: contact_state(info, u, r) for pair, info in sysm["contact_info"].items()}
        scale = max([abs(d["lam"]) for st in states.values() for d in st] + [1e-30])
        tol_f = 1e-6 * scale
        rel_c, act_c = 0, 0
        flips = state.setdefault("flips", {})
        for pair, st in states.items():
            rel = state.setdefault("contact", {}).setdefault(pair, set())
            for d in st:
                fk = (pair, d["P"])
                if d["P"] in rel:
                    if d["gap"] > tol_g and flips.get(fk, 0) < MAX_FLIPS:        # a node that keeps flipping stays open: a slight overlap, never a tensile tie
                        rel.discard(d["P"]); act_c += 1; flips[fk] = flips.get(fk, 0) + 1
                elif d["lam"] > tol_f:
                    rel.add(d["P"]); rel_c += 1; flips[fk] = flips.get(fk, 0) + 1
        changes += rel_c + act_c
        if rel_c or act_c:
            log(f"      contact: {rel_c} nodes opened (tension), {act_c} closed (penetration)")
    if sysm["bolt_info"] and sysm.get("bearing", "unilateral") == "unilateral":      # a bilateral bearing keeps every row
        bs = {(bi["bolt"], bi["module"]): _bearing_state(bi, u, r) for bi in sysm["bolt_info"]}
        scale = max([abs(d["lam"]) for st in bs.values() for d in st.values() if d["active"]] + [1e-30])
        tol_f = 1e-6 * scale
        rel_b, act_b = 0, 0
        for key, st in bs.items():
            rel = state.setdefault("bearing", {}).setdefault(key, set())
            flips = state.setdefault("flips", {})
            for node, d in st.items():
                fk = (key, node)
                if d["active"]:
                    if d["lam"] < -tol_f:                             # pulled: released (the centring springs keep a section with no bearing definite)
                        rel.add(node); rel_b += 1; flips[fk] = flips.get(fk, 0) + 1
                elif d["pen"] > tol_g and flips.get(fk, 0) < MAX_FLIPS:   # a node that keeps flipping stays released: a slight overlap, never a pull
                    rel.discard(node); act_b += 1; flips[fk] = flips.get(fk, 0) + 1
        changes += rel_b + act_b
        if rel_b or act_b:
            log(f"      bearing: {rel_b} nodes released (pulled), {act_b} closed (overlap)")
    return changes


def state_key(state):
    return (tuple(sorted((k, tuple(sorted(v))) for k, v in state.get("contact", {}).items() if v)),
            tuple(sorted((k, tuple(sorted(v))) for k, v in state.get("bearing", {}).items() if v)))


def copy_state(state):
    return dict(contact={k: set(v) for k, v in state.get("contact", {}).items()}, bearing={k: set(v) for k, v in state.get("bearing", {}).items()},
                flips=dict(state.get("flips", {})))


MAX_PASSES = 30          #: passes of the active set per case (every pass is a factorisation)


def solve_active(make_system, f, state, tie, log=print, max_iter=MAX_PASSES, tol=ACTIVE_TOL):
    """Solve for the load ``f`` with the active set iterated to a fixed point:
    ``make_system(state)`` builds and factorises the system of a state, ``state``
    is the starting set (the settled set of the previous case is a good start, the
    all-closed set the plain one).  The iteration stops when no node changes, or
    when every condition left is below ``tol`` of the scale of the pass (a tensile
    multiplier below a thousandth of the largest pressure, a penetration below a
    thousandth of the largest displacement, and the same for the bearing), which
    cuts the long tail of passes that move a few boundary nodes at the cost of a
    factorisation each.  Returns (sysm, u, res, R, full, state, passes,
    violations), the last the ``kkt_violations`` of the final state with the
    counts and the relative magnitudes left."""
    state = copy_state(state)
    state["flips"] = {}                                       # the flip counts belong to one case
    it = 0
    while True:
        sysm = make_system(state)
        u, res, R, full = solve_load(sysm, f)
        if not has_contact(tie) and not (sysm["bolt_info"] and sysm.get("bearing", "unilateral") == "unilateral"):
            return sysm, u, res, R, full, state, 0, dict(total=0, within=0.0)
        viol = kkt_violations(sysm, u, f, state, tie)        # on the solution of this pass, before the set is changed
        if viol["within"] <= tol:
            if viol["total"]:
                log(f"      active set settled after {it} passes within {viol['within']:.1e} of the scale ({viol['total']} conditions below the tolerance)")
            return sysm, u, res, R, full, state, it, viol
        changes = update_active_set(sysm, u, f, state, tie, log)
        if changes == 0 or it >= max_iter:
            if changes:
                log(f"      active set not settled after {it} passes ({changes} changes in the last, {viol['total']} conditions violated, within {viol['within']:.1e})")
            elif viol["total"]:
                log(f"      active set settled after {it} passes; {viol['total']} conditions left by the flip guard (open nodes with a slight overlap) "
                    f"(tension {viol['contact_tension']}, penetration {viol['contact_penetration']}, pulled {viol['bearing_pulled']}, overlap {viol['bearing_overlap']})")
            return sysm, u, res, R, full, state, it, viol
        it += 1


def bolt_results(mesh, bolts, sysm, u, f, bolt_mat):
    """Per bolt: the shank forces at its two ends from the beam, N (tension positive,
    the pretension included), V and M, the stresses sigma_N = N/A, sigma_M = M/W,
    tau = V/A, the von Mises value and f_yb / sigma_vM; per plate the largest
    bearing pressure of the shank on the wall and the head pressure on the annulus."""
    r = sysm["K"] @ u - f
    out = []
    by_key = {(bi["bolt"], bi["module"]): bi for bi in sysm["bolt_info"]}
    for b in bolts:
        qa, qb = q_base(mesh, b["index"], 0), q_base(mesh, b["index"], 1)
        q = np.concatenate([u[qa:qa + 6], u[qb:qb + 6]])
        fq = np.concatenate([f[qa:qa + 6], f[qb:qb + 6]])
        r_end = b["Kb"] @ q - fq                                # the force each plate exerts on its end of the shank (bolt frame)
        rA, rB = r_end[:6], r_end[6:]
        N = float(rB[2])                                        # plate B pulls its end along the axis: tension
        V = float(np.hypot(rA[0], rA[1]))
        M = float(max(np.hypot(rA[3], rA[4]), np.hypot(rB[3], rB[4])))
        pr = b["props"]
        s_N, s_M, tau = N / pr["A"], M / pr["W"], V / pr["A"]
        s_vm = float(np.sqrt((abs(s_N) + s_M) ** 2 + 3 * tau ** 2))
        plates = {}
        for m in (b["ref"], b["new"]):
            bi = by_key[(b["index"], m)]
            st = _bearing_state(bi, u, r)
            wall = [d for d in st.values() if d["kind"] == "wall"]
            head = [d for d in st.values() if d["kind"] == "head"]
            p_bear = max([d["lam"] / d["area"] for d in wall if d["active"] and d["area"] > 0] + [0.0])
            p_head = max([d["lam"] / d["area"] for d in head if d["active"] and d["area"] > 0] + [0.0])
            t = bi["sets"]["t"]
            plates[str(m)] = dict(p_bear_max=float(p_bear), p_bear_mean=float(V / (2 * b["r_b"] * t)),
                                  wall_active=sum(1 for d in wall if d["active"]), wall_released=sum(1 for d in wall if not d["active"]),
                                  p_head_max=float(p_head), p_head_mean=float(max(N, 0.0) / (np.pi * (b["r_head"] ** 2 - b["r_b"] ** 2))),
                                  head_active=sum(1 for d in head if d["active"]), head_released=sum(1 for d in head if not d["active"]), t=float(t))
        out.append(dict(index=b["index"], ref=b["ref"], new=b["new"], N=N, V=V, M=M, sigma_N=float(s_N), sigma_M=float(s_M), tau=float(tau),
                        sigma_vM=s_vm, factor=float(bolt_mat["f_yb"] / s_vm) if s_vm > 0 else float("inf"), plates=plates))
    return out


class _Cholesky:
    """Supernodal Cholesky factorisation of CHOLMOD (cholespy): K_r is symmetric
    positive definite once the constraints are eliminated, the factorisation is
    done once per system and every load case is a pair of triangular solves."""
    kind = "cholesky"

    def __init__(self, Kr):
        from cholespy import CholeskySolverD, MatrixType
        C = Kr.tocoo()
        self.n = Kr.shape[0]
        self.solver = CholeskySolverD(self.n, C.row.astype(np.int32), C.col.astype(np.int32), C.data.astype(np.float64), MatrixType.COO)

    def solve(self, b):
        x = np.zeros(self.n)
        self.solver.solve(np.ascontiguousarray(b, dtype=np.float64), x)
        return x


class _Direct:
    """SuperLU factorisation (COLAMD ordering), for systems up to a few 10^4 dofs."""
    kind = "direct"

    def __init__(self, Kr):
        self.lu = spla.splu(Kr.tocsc(), permc_spec="COLAMD")

    def solve(self, b):
        return self.lu.solve(b)


class _AMG:
    """Smoothed-aggregation algebraic multigrid (pyamg) with the rigid-body modes
    as near-nullspace, preconditioning conjugate gradients to a relative residual
    of 1e-8: memory and work linear in the problem size."""
    kind = "amg"

    def __init__(self, Kr, nodes, keep):
        import pyamg
        X = nodes
        B = np.zeros((max(3 * len(X), int(keep.max()) + 1), 6))     # the generalised bolt dofs (beyond the nodes) carry no rigid-body mode
        B[0:3 * len(X):3, 0] = B[1:3 * len(X):3, 1] = B[2:3 * len(X):3, 2] = 1.0
        B[0:3 * len(X):3, 3], B[1:3 * len(X):3, 3] = -X[:, 1], X[:, 0]
        B[1:3 * len(X):3, 4], B[2:3 * len(X):3, 4] = -X[:, 2], X[:, 1]
        B[0:3 * len(X):3, 5], B[2:3 * len(X):3, 5] = X[:, 2], -X[:, 0]
        Br = np.linalg.qr(B[keep])[0]                 # rigid-body modes of the retained dofs (T is the identity there)
        self.ml = pyamg.smoothed_aggregation_solver(Kr.tocsr(), B=Br, strength="symmetric", max_coarse=500)
        self.Kr = Kr
        self.iterations, self.residual = 0, 0.0

    def solve(self, b):
        res = []
        x = self.ml.solve(b, tol=1e-8, accel="cg", maxiter=500, residuals=res)
        self.iterations, self.residual = len(res), float(res[-1] / max(res[0], 1e-300))
        return x


AMG_ABOVE = 400000          #: dofs above which "auto" turns to multigrid instead of the Cholesky factorisation


class _Dump:
    """FE_LINSOLVE_DUMP=<folder>: writes K_r, the right-hand side and the rigid-body modes of the retained dofs at a solve
    (krylov.dump_system, which may stop the process), then solves with the solver make_solver would have made."""

    def __init__(self, Kr, nodes, keep, make):
        self.Kr, self.nodes, self.keep, self.make, self.inner = Kr, np.asarray(nodes), np.asarray(keep), make, None
        self.kind = "dump"

    def solve(self, b):
        from .krylov import dump_system, rigid_modes
        X = self.nodes
        B = rigid_modes(X, max(3 * len(X), int(self.keep.max()) + 1), 3 * len(X))[self.keep]
        dump_system(self.Kr, b, B, None, os.environ.get("FE_LINSOLVE_DUMP_TAG", "linear"))
        if self.inner is None:
            self.inner = self.make()
        return self.inner.solve(b)


def make_solver(Kr, nodes, keep, solver="auto", tick=None):
    """The solver of K_r (see _build_solver); with FE_LINSOLVE_DUMP set, wrapped in _Dump, which writes the system first."""
    if os.environ.get("FE_LINSOLVE_DUMP"):
        return _Dump(Kr, nodes, keep, lambda: _build_solver(Kr, nodes, keep, solver, tick))
    return _build_solver(Kr, nodes, keep, solver, tick)


def _build_solver(Kr, nodes, keep, solver="auto", tick=None):
    """``"cholesky"`` (CHOLMOD through cholespy, the default of ``"auto"`` when it is
    installed and the system has at most ``AMG_ABOVE`` dofs), ``"direct"`` (SuperLU),
    ``"amg"`` (pyamg) or ``"auto"``: Cholesky, else multigrid above 30 000 dofs when
    pyamg is installed, else SuperLU."""
    tick = tick or (lambda p, m: None)
    n = Kr.shape[0]
    have = lambda mod: __import__("importlib").util.find_spec(mod) is not None
    if solver == "auto":
        if have("cholespy") and n <= AMG_ABOVE:
            solver = "cholesky"
        elif have("pyamg") and n > 30000:
            solver = "amg"
        else:
            solver = "direct"
    tick(40, f"{'multigrid setup' if solver == 'amg' else 'factorising'} K_r ({n} dofs, {solver})")
    if solver == "cholesky":
        return _Cholesky(Kr)
    return _AMG(Kr, nodes, keep) if solver == "amg" else _Direct(Kr)


def solve_load(sysm, f):
    """u, residual, the reactions R (3N,) at the fixed dofs and the handed
    residual ``full`` (3N,) for one load vector.

    With a particular solution g (imposed displacements) the reduced right-hand
    side is T^T (f - K g) and u = T u_r + g.  r holds every constraint force.  At
    a slave dof it is the tie force, which its masters carry with the resolved
    weights, so the reaction of a fixed dof is its own entry plus the tie forces
    handed to it: R = r + Wf^T r_slaves at the fixed dofs, zero elsewhere (the
    internal tie forces cancel in pairs).  ``full`` is that sum at every dof,
    zero at the retained ones; at the nodes of an imposed displacement
    ``node_constraint_force`` turns it into the force the displacement needs."""
    T, lu, Kr, K, Wf, slaves = sysm["T"], sysm["lu"], sysm["Kr"], sysm["K"], sysm["Wf"], sysm["slaves"]
    g = sysm.get("g")
    imposed = g is not None and np.any(g)
    fr = T.T @ (f - K @ g) if imposed else T.T @ f
    ur = lu.solve(fr)
    u = T @ ur + (g if imposed else 0.0)
    res = np.linalg.norm(Kr @ ur - fr) / max(np.linalg.norm(fr), 1e-30)
    r = K @ u - f
    fixed = np.zeros(len(r), dtype=bool)
    fixed[sysm["fixed"]] = True                      # the eliminated dofs, per dof (a vertical facet leaves u_z free)
    tied = ~fixed[slaves]                            # slave dofs with masters (the fixed dofs are slaves without)
    full = r + Wf[tied].T @ r[slaves[tied]]          # tie forces handed on to the dofs that finally carry them
    R = np.where(fixed, full, 0.0)
    return u, res, R, full


def run_case(spec, out_dir=None, verbose=True, write_html=True, progress=None):
    """Geometry, mesh, solution and post-processing of one case; returns ``Results``
    (and writes ``<out_dir>/<name>_results.json`` plus the explorer page)."""
    case = load_case(spec)
    log = print if verbose else (lambda *a, **k: None)
    tick = progress or (lambda pct, msg: None)
    t0 = time.time()
    name = case.get("name", "case")
    tick(1, "building the geometry")
    kind = case.get("kind", "TMSE")
    material = dict(case.get("material") or {})
    reinf = {k: material[k] for k in ("l_x", "l_y", "n_layers") if k in material}      # the reinforcement grid the package lays
    mod = build_module({**(case.get("parameters") or {}), **reinf})
    instructions = resolve_instructions(case.get("assembly", case.get("instructions", "unit")))
    from .real_assembly import case_solids
    solids, mod = case_solids(case, mod, kind, instructions)
    solids = apply_lines(solids, case)
    by_index = {s["index"]: s for s in solids}
    pairs = touching_facets(solids)
    if case.get("real"):                                          # the tested stacking: bolts at the measured holes when the corners are in contact
        from .real_assembly import case_bolts
        bolts = case_bolts(case, solids)                          # builder "package" (the WB2.0 runs, 27 Nov 2026): the package's bolts
    else:
        bolts = bolt_records(mod, kind, instructions, solids, pairs)
    tie = case.get("tie") or ("contact" if bolts else "nts")
    if case.get("real") and tie == "contact" and case["real"].get("builder") != "package":   # the tested stacking: contact only where a corner module rests on a pad
        from .real_assembly import ties as real_ties
        tie = real_ties(solids, pairs)
    bearing = case.get("bearing", "unilateral")                   # "unilateral": the shank only pushes on the wall; "bilateral": two-sided (linear)
    if tie == "contact" and not bolts:
        if pairs:
            raise ValueError(f"the contact interface needs bolts: kind {kind} has none, use a bonded tie (nts, mortar) or the kind TMSEB or TMSB")
        tie = "nts"                                               # a single module: no interface, the tie has nothing to act on
    nonlinear = has_contact(tie) or (bool(bolts) and bearing == "unilateral")
    bolt_mat = bolt_material(material)
    mat, per_module = homogenise_modules(material, solids, mod.h)
    mat["modules"] = per_module
    if bolts:
        mat["bolt"] = dict(bolt_mat, d_b=2 * bolts[0]["r_b"], d_head=2 * bolts[0]["r_head"], n=len(bolts))
    l_e = float(case.get("mesh_size", mod.h))
    if case_element(case) != "TET10":
        check_swept_case(case, kind, bolts, tie, pairs)               # what the linear run does not carry on Hex20 yet
    mesh = mesh_case(case, solids, l_e, tick=lambda msg: tick(4, msg))
    mesh.spec_cache = {}
    prepare_bolts(mesh, bolts, bolt_mat)
    n_total = n_total_dofs(mesh, bolts)
    log(f"[{time.time() - t0:5.1f}s] {kind} assembly, {len(solids)} modules, {len(pairs)} interface pairs ({tie}), "
        f"mesh l_e = {l_e:g}: {len(mesh.nodes)} nodes, {len(elements_of(mesh))} {element_name(mesh)}, {mesh.n_dofs} dofs"
        + (f", {mesh.n_layers} layers, scaled Jacobian min {mesh.quality['sj_min']:.3f}, {len(step_wall_rows(mesh)) // 3} step-wall slave nodes" if is_hex(mesh) else "")
        + (f" + {12 * len(bolts)} of {len(bolts)} bolts (holes at {mesh.hole_size:g} mm)" if bolts else "")
        + (", symmetric (every piece from mirrored copies of one quarter mesh)" if getattr(mesh, "symmetric", False) else ", every module meshed on its own"))

    E_mod = {m["module"]: m["E"] for m in per_module}
    rho_mod = {m["module"]: m["rho"] for m in per_module}
    E_e = np.array([E_mod[int(m)] for m in element_module(mesh)])                       # per-module material, per element
    rho_e = np.array([rho_mod[int(m)] for m in element_module(mesh)])
    log(f"[{time.time() - t0:5.1f}s] material: " + ", ".join(f"module {m['module']} V_f = {100 * m['V_f']:.2f} %, E = {m['E']:.0f} MPa" for m in per_module[:6])
        + (" ..." if len(per_module) > 6 else "") + f"; nominal V_f = {100 * mat['V_f']:.2f} %")
    loads = case.get("loads", [])
    pre = [e for e in loads if e["type"] == "pretension"]
    if pre and not bolts:
        raise ValueError("a pretension entry needs bolts (kind TMSEB or TMSB)")
    PRE = [dict(pre[0], F_p=sum(float(e["F_p"]) for e in pre))] if pre else []             # one permanent action of every force case
    G_always = bool(case.get("self_weight", True))                                          # the self-weight is a permanent action of every case
    G_ENTRY = {"type": "self_weight"}
    force = [(k, e) for k, e in enumerate(loads) if e["type"] not in ("displacement", "pretension") and not (G_always and e["type"] == "self_weight")]
    disp = [(k, e) for k, e in enumerate(loads) if e["type"] == "displacement"]
    if not (force or disp or G_always):
        raise ValueError("the case has no load entry")
    with_G = (lambda e: e["type"] != "self_weight") if G_always else (lambda e: bool(e.get("with_self_weight")) and e["type"] != "self_weight")

    def ename(k, e):
        base = e.get("name") or (f"{e['type']}_{k}" if sum(1 for x in loads if x["type"] == e["type"]) > 1 else e["type"])
        return base + ("+G" if with_G(e) and not G_always else "")

    entries = [("self_weight", [G_ENTRY] + PRE, None)] if G_always else []                       # (name, entries summed, imposed displacement or None)
    entries += [(ename(k, e), ([e, G_ENTRY] if with_G(e) else [e]) + PRE, None) for k, e in force]
    if len(force) > 1:
        no_G = [e for _, e in force if e["type"] != "self_weight"]
        entries.append(("all", no_G + ([G_ENTRY] if G_always or len(no_G) < len(force) or any(with_G(e) for e in no_G) else []) + PRE, None))   # self-weight once
    entries += [(ename(k, e), ([e, G_ENTRY] if with_G(e) else [e]) + PRE, e) for k, e in disp]
    n_steps = (1 if (force or G_always) else 0) + len(entries)           # the base factorisation, then one step per case
    step = [0]

    def step_tick():                                                     # 0..100 of a step mapped to its share of 10..98 %
        i = step[0]
        step[0] += 1
        return lambda pct, msg: tick(10 + 88 * (i + max(0.0, min(100.0, pct)) / 100) / n_steps, msg)

    shared = dict(K=None, info=None, systems={})
    N3 = mesh.n_dofs

    def system(sub, pres, state=None):
        """The factorised system of a constraint set (imposed entry, active set), cached by its key; the last two are kept."""
        key = (id(pres), state_key(state or {}))
        if key in shared["systems"]:
            return shared["systems"][key]
        s = assemble_and_factor(mesh, by_index, pairs, case.get("supports", []), mat, log, t0, tie, sub,
                                case.get("solver", "auto"), E=E_e, K=shared["K"], prescribed=pres, bolts=bolts, state=state, bearing=bearing)
        shared["K"] = s["K"]
        if shared["info"] is None:
            shared["info"] = dict(retained=int(len(s["keep"])), tie_rows=int(s["n_tie"]), solver=s["lu"].kind)
        if len(shared["systems"]) >= 2:
            shared["systems"].pop(next(iter(shared["systems"])))
        shared["systems"][key] = s
        return s

    def solve_state(sub, pres, f, entries_of=None):
        """Solve ``f`` under the constraint set of ``pres`` with the active set settled (identity when the
        model is linear); a case starts from the settled set of the previous one (warm start), the first
        case from the settled set of the same case on a coarse mesh (``coarse_start``, element size
        doubled, holes at 1.5 times), mapped node by node, or from the all-closed set."""
        if not nonlinear:
            sysm = system(sub, pres)
            u, res, Rn, full = solve_load(sysm, f)
            return sysm, u, res, Rn, full, {}, 0, dict(total=0)
        start = shared.get("last_state")
        if start is None and case.get("coarse_start", True) and len(mesh.nodes) > 20000 and entries_of is not None:
            start = coarse_start(entries_of, pres)
        out = solve_active(lambda st: system(sub, pres, st), f, start or {}, tie, log)
        shared["last_state"] = out[5]
        return out

    def coarse_start(group, pres):
        """The settled active set of the case on a coarse mesh of the same solids and bolts, mapped to the
        fine mesh: every fine slave node of a pair takes the state of the nearest coarse slave node of that
        pair, every fine wall or head node of a fastening point that of the nearest coarse one.  A coarse
        pass costs a fifth of a fine one, so the fine iteration starts near its fixed point."""
        import copy
        t1 = time.time()
        try:
            c_bolts = copy.deepcopy([{k: v for k, v in b.items() if k not in ("sets", "Kb", "props", "mat")} for b in bolts])
            c_solids = [dict(sd, holes=[dict(h) for h in sd.get("holes") or []]) for sd in solids]
            c_mesh = mesh_assembly(c_solids, 2.0 * l_e, hole_size=1.5 * mesh.hole_size if mesh.hole_size else None)
            prepare_bolts(c_mesh, c_bolts, bolt_mat)
            c_by = {sd["index"]: sd for sd in c_solids}
            c_E = np.array([E_mod[int(m)] for m in c_mesh.tet_module]); c_rho = np.array([rho_mod[int(m)] for m in c_mesh.tet_module])
            c_f = np.zeros(n_total_dofs(c_mesh, c_bolts))
            for e in group:
                c_f += load_vector(e, c_mesh, c_by, c_rho, c_bolts)
            c_shared = {}

            def c_system(st):
                sc = assemble_and_factor(c_mesh, c_by, pairs, case.get("supports", []), mat, lambda *a, **k: None, t0, tie, None, case.get("solver", "auto"),
                                         E=c_E, K=c_shared.get("K"), prescribed=pres, bolts=c_bolts, state=st, bearing=bearing)
                c_shared["K"] = sc["K"]
                return sc

            c_sysm, c_u, _, _, _, c_state, c_it, c_viol = solve_active(c_system, c_f, {}, tie, lambda *a, **k: None)
            start = dict(contact={}, bearing={})
            from scipy.spatial import cKDTree
            for pair, info in c_sysm["contact_info"].items():
                rel = c_state.get("contact", {}).get(pair, set())
                c_nodes = np.array([d["node"] for d in info["nodes"]]); c_open = np.array([d["node"] in rel for d in info["nodes"]])
                f_info = mesh.spec_cache.get(("contact", pair)) or contact_specs(mesh, by_index, pair)[1]
                mesh.spec_cache[("contact", pair)] = f_info
                f_nodes = np.array([d["node"] for d in f_info["nodes"]])
                _, near = cKDTree(c_mesh.nodes[c_nodes]).query(mesh.nodes[f_nodes])
                start["contact"][pair] = {int(n) for n, o in zip(f_nodes, c_open[near]) if o}
            for bi in c_sysm["bolt_info"]:
                key = (bi["bolt"], bi["module"]); rel = c_state.get("bearing", {}).get(key, set())
                c_nodes = np.array([d["node"] for d in bi["info"]["nodes"]]); c_rel = np.array([d["node"] in rel for d in bi["info"]["nodes"]])
                b = next(bb for bb in bolts if bb["index"] == bi["bolt"])
                f_info = mesh.spec_cache.get(("bolt", bi["bolt"], bi["module"]))
                if f_info is None:
                    f_info = bolt_specs(b["sets"][bi["module"]], b["u"], q_base(mesh, bi["bolt"], bi["side"]), bi["side"])[1]
                    mesh.spec_cache[("bolt", bi["bolt"], bi["module"])] = f_info
                f_nodes = np.array([d["node"] for d in f_info["nodes"]])
                _, near = cKDTree(c_mesh.nodes[c_nodes]).query(mesh.nodes[f_nodes])
                start["bearing"][key] = {int(n) for n, o in zip(f_nodes, c_rel[near]) if o}
            log(f"[{time.time() - t0:5.1f}s] coarse start: {len(c_mesh.nodes)} nodes, {c_it} passes in {time.time() - t1:.0f} s, "
                f"{sum(len(v) for v in start['contact'].values())} open and {sum(len(v) for v in start['bearing'].values())} released nodes mapped to the fine mesh")
            return start
        except Exception as e:                                        # the coarse start is an accelerator only
            log(f"[{time.time() - t0:5.1f}s] coarse start skipped: {type(e).__name__}: {e}")
            return None

    base = system(step_tick(), None) if (force or G_always) else None
    if PRE:                                                               # calibrate the initial force: the shank force is linear in F_0 within an active set
        f0 = load_vector(dict(PRE[0], F_0=PRE[0]["F_p"]), mesh, by_index, rho_e, bolts)
        sysm0, u0, _, _, _, _, n0, _ = solve_state(lambda p, m: None, None, f0)
        N1 = np.mean([b["N"] for b in bolt_results(mesh, bolts, sysm0, u0, f0, bolt_mat)])
        PRE[0]["F_0"] = float(PRE[0]["F_p"] ** 2 / N1) if N1 > 0 else float(PRE[0]["F_p"])
        log(f"[{time.time() - t0:5.1f}s] pretension: F_p = {PRE[0]['F_p'] / 1000:.3g} kN per shank needs the initial force F_0 = {PRE[0]['F_0'] / 1000:.3g} kN "
            f"(the plates under the heads take the rest; {n0} active-set passes)")
    skin = skin_of_any(mesh, by_index)
    cases = []
    for cname, group, pres in entries:
        st = step_tick()
        sub = (lambda p, m: st(0.6 * p, m)) if pres is not None else (lambda p, m: st(0.1 * p, m))
        if pres is None:
            sysm = base
        else:                                                            # its own constraint set: factorised on its own, K shared
            sysm = system(sub, pres)
        st(65 if pres is not None else 10, f"load case {cname}: solving and post-processing")
        f = np.zeros(n_total)
        for e in group:
            f += load_vector(e, mesh, by_index, rho_e, bolts)
        Ftot = f[:N3].reshape(-1, 3).sum(axis=0)
        F_ref = max(float(np.linalg.norm(Ftot)), float(np.abs(f[N3:]).sum()), 1e-30)      # the scale of the equilibrium defect (a pretension alone has no resultant)
        X_n = mesh.nodes
        L_a = float(np.linalg.norm(X_n.max(axis=0) - X_n.min(axis=0)))   # size of the assembly, the lever arm the moment defect is scaled with
        moment = lambda P, Fn: np.cross(X_n[P] if P is not None else X_n, Fn).sum(axis=0)   # resultant moment about the origin of nodal forces
        M_f = moment(None, f[:N3].reshape(-1, 3))              # moment of the applied loads
        lam, Fj, u_imp, sym = 1.0, None, None, sysm["sym"]
        passes, changes, combined = 0, dict(total=0), False
        if pres is None:
            sysm, u, res, Rn, full, _, passes, changes = solve_state(sub, None, f, group)   # Rn: reactions at the fixed dofs, full: every constraint force
            M_R = moment(None, Rn[:N3].reshape(-1, 3))
            sig, eps = nodal_sig_eps(mesh, u[:N3], E_e, mat["nu"])
            s1, s3, vm = el.principal_and_vm(sig)
            U = u[:N3].reshape(-1, 3)
            R = Rn[:N3].reshape(-1, 3).sum(axis=0)
            F = float(np.linalg.norm(Ftot))
            u_full, f_full = u, f
        elif nonlinear and np.any(f):                                    # one combined state: the prescribed set with the self-weight (and pretension), no superposition
            combined = True
            sysm, u_c, res, Rn_c, full_c, _, passes, changes = solve_state(sub, pres, f, group)
            imposed, basis = sysm["imposed_nodes"], sysm["imposed_basis"]
            J = np.array([node_constraint_force(basis[int(P)], full_c[:N3].reshape(-1, 3)[P]) for P in imposed]).reshape(-1, 3)
            Rs = Rn_c[:N3].reshape(-1, 3).copy(); Rs[imposed] = 0.0
            Fj, R, M_R = J.sum(axis=0), Rs.sum(axis=0), moment(imposed, J) + moment(None, Rs)
            sig, eps = nodal_sig_eps(mesh, u_c[:N3], E_e, mat["nu"])
            s1, s3, vm = el.principal_and_vm(sig)
            U = u_c[:N3].reshape(-1, 3)
            u_full, f_full = u_c, f
            F = float(np.linalg.norm(Fj))
            u_imp = float(np.linalg.norm(pres["u"]))
            K_tan = F / max(u_imp, 1e-30)
        else:
            sysm, u_b, res, Rn_b, full_b, _, passes, changes = solve_state(sub, pres, np.zeros(n_total), [])   # the imposed displacement alone
            imposed, basis = sysm["imposed_nodes"], sysm["imposed_basis"]
            def jack(full):                                                                 # the force vectors (n_imposed, 3) the imposed displacement needs
                return np.array([node_constraint_force(basis[int(P)], full[:N3].reshape(-1, 3)[P]) for P in imposed]).reshape(-1, 3)

            def sup(Rn):                                                                    # the nodal reactions (N, 3) of the supports alone
                Rs = Rn[:N3].reshape(-1, 3).copy()
                Rs[imposed] = 0.0
                return Rs

            sig_b, eps_b = nodal_sig_eps(mesh, u_b[:N3], E_e, mat["nu"])
            J_b, Rs_b = jack(full_b), sup(Rn_b)
            Fj_b, R_b, M_b = J_b.sum(axis=0), Rs_b.sum(axis=0), moment(imposed, J_b) + moment(None, Rs_b)
            if np.any(f):                                                                   # self-weight (or other loads) with the set held still
                u_g, res_g, Rn_g, full_g = solve_load(dict(sysm, g=None), f)
                sig_g, eps_g = nodal_sig_eps(mesh, u_g, E_e, mat["nu"])
                J_g, Rs_g, res = jack(full_g), sup(Rn_g), max(res, res_g)
                Fj_g, R_g, M_g = J_g.sum(axis=0), Rs_g.sum(axis=0), moment(imposed, J_g) + moment(None, Rs_g)
            else:
                u_g, sig_g, eps_g, Fj_g, R_g, M_g = np.zeros_like(u_b), np.zeros_like(sig_b), np.zeros_like(eps_b), np.zeros(3), np.zeros(3), np.zeros(3)
            if pres.get("scale", "f_ct") == "f_ct":
                lam = crack_factor(sig_g, sig_b, mat["f_ct"])  # the state where sigma_1,max reaches the tensile strength
            U = (u_g + lam * u_b)[:N3].reshape(-1, 3)
            u_full, f_full = u_g + lam * u_b, f
            sig = sig_g + lam * sig_b
            s1, s3, vm = el.principal_and_vm(sig)
            eps = eps_g + lam * eps_b
            Fj, R, M_R = Fj_g + lam * Fj_b, R_g + lam * R_b, M_g + lam * M_b
            F = float(np.linalg.norm(Fj))
            u_imp = lam * float(np.linalg.norm(pres["u"]))
            K_tan = float(np.linalg.norm(Fj_b)) / max(float(np.linalg.norm(pres["u"])), 1e-30)
        e1, e3 = el.principal_strains(eps)
        w = float(-U[:, 2].min())
        idx = skin["index"]
        fields = {                                               # the displacements in x, y, z, then the total, then the stresses
            "u_x": dict(values=U[idx, 0], unit="mm", signed=True, label="displacement u_x"),
            "u_y": dict(values=U[idx, 1], unit="mm", signed=True, label="displacement u_y"),
            "u_z": dict(values=U[idx, 2], unit="mm", signed=True, label="displacement u_z"),
            "|u|": dict(values=np.linalg.norm(U[idx], axis=1), unit="mm", signed=False, label="total displacement |u|"),
            "sigma_1": dict(values=s1[idx], unit="MPa", signed=True, label="largest principal stress σ₁"),
            "sigma_2": dict(values=(sig[:, :3].sum(1) - s1 - s3)[idx], unit="MPa", signed=True, label="middle principal stress σ₂"),
            "sigma_3": dict(values=s3[idx], unit="MPa", signed=True, label="smallest principal stress σ₃"),
            "sigma_vM": dict(values=vm[idx], unit="MPa", signed=False, label="von Mises stress σᵥᴹ"),
            "eps_1": dict(values=1000 * e1[idx], unit="‰", signed=True, label="largest principal strain ε₁"),
            "eps_2": dict(values=1000 * (eps[:, :3].sum(1) - e1 - e3)[idx], unit="‰", signed=True, label="middle principal strain ε₂"),
            "eps_3": dict(values=1000 * e3[idx], unit="‰", signed=True, label="smallest principal strain ε₃"),
        }
        s1max = float(s1.max())
        if pres is None and any(e["type"] == "self_weight" for e in group) and len([e for e in group if e["type"] != "pretension"]) > 1:
            F_G = float(np.linalg.norm(load_vector(G_ENTRY, mesh, by_index, rho_e, bolts)[:N3].reshape(-1, 3).sum(axis=0)))
        else:
            F_G = None
        bolt_rows_out, contact_out, extra = [], {}, []
        if bolts:
            bolt_rows_out = bolt_results(mesh, bolts, sysm, u_full, f_full, bolt_mat)
            b_N = max(bolt_rows_out, key=lambda b: abs(b["N"])); b_V = max(bolt_rows_out, key=lambda b: b["V"]); b_s = max(bolt_rows_out, key=lambda b: b["sigma_vM"])
            p_bear = max((pl["p_bear_max"], b["index"], m) for b in bolt_rows_out for m, pl in b["plates"].items())
            p_head = max((pl["p_head_max"], b["index"], m) for b in bolt_rows_out for m, pl in b["plates"].items())
            extra += [
                dict(name="N_b,max", value=b_N["N"] / 1000, unit="kN", note=f"largest shank force in magnitude (tension positive, bolt {b_N['index']})"),
                dict(name="V_b,max", value=b_V["V"] / 1000, unit="kN", note=f"largest shank shear (bolt {b_V['index']})"),
                dict(name="sigma_b,max", value=b_s["sigma_vM"], unit="MPa", note=f"largest von Mises stress of a shank, (|N|/A + M/W)^2 + 3 (V/A)^2 (bolt {b_s['index']})"),
                dict(name="lambda_b", value=bolt_mat["f_yb"] / b_s["sigma_vM"] if b_s["sigma_vM"] > 0 else float("nan"), unit="-", note="f_yb / sigma_b,max, the factor on the load to yield the most stressed shank"),
                dict(name="p_bear,max", value=p_bear[0], unit="MPa", note=f"largest bearing pressure of a shank on its hole wall (bolt {p_bear[1]}, module {p_bear[2]}); 3 f_c = {3 * mat['f_c']:.0f} MPa is the bound of a partially loaded area"),
                dict(name="p_head,max", value=p_head[0], unit="MPa", note=f"largest pressure of a head on its annulus (bolt {p_head[1]}, module {p_head[2]})"),
            ]
        if has_contact(tie):
            r_full = sysm["K"] @ u_full - f_full
            sts = {pair: contact_state(info, u_full, r_full) for pair, info in sysm["contact_info"].items()}
            rel = sysm["state"].get("contact", {})
            closed = [d for pair, stt in sts.items() for d in stt if d["P"] not in rel.get(pair, set())]
            opened = [d for pair, stt in sts.items() for d in stt if d["P"] in rel.get(pair, set())]
            contact_out = dict(closed=len(closed), open=len(opened), p_max=max([d["p"] for d in closed] + [0.0]),
                               gap_max=max([d["gap"] for d in opened] + [0.0]), opening_max=max([-d["gap"] for d in opened] + [0.0]),
                               slip_max=max([d["slip"] for d in closed + opened] + [0.0]), passes=int(passes), unsettled=int(changes["total"]),
                               violations=changes if changes.get("contact_tension") is not None else kkt_violations(sysm, u_full, f_full, sysm["state"], tie),
                               pairs={",".join(map(str, pair)): dict(closed=sum(1 for d in stt if d["P"] not in rel.get(pair, set())), open=sum(1 for d in stt if d["P"] in rel.get(pair, set())),
                                                                    p_max=max([d["p"] for d in stt if d["P"] not in rel.get(pair, set())] + [0.0])) for pair, stt in sts.items()})
            extra += [
                dict(name="p_c,max", value=contact_out["p_max"], unit="MPa", note=f"largest contact pressure; {contact_out['closed']} slave nodes closed, {contact_out['open']} open"),
                dict(name="opening", value=contact_out["opening_max"], unit="mm", note="largest opening of the interfaces (open nodes)"),
                dict(name="penetration", value=contact_out["gap_max"], unit="mm", note="largest penetration left at an open node, zero within the tolerance when the active set is settled"),
                dict(name="slip", value=contact_out["slip_max"], unit="mm", note="largest tangential slip across an interface, what friction would have to stop"),
                dict(name="passes", value=float(passes), unit="-", note="active-set passes to the fixed point"),
                dict(name="violations", value=float(contact_out["violations"]["total"]), unit="-",
                     note="conditions left on the final state, all below the tolerance: " + ", ".join(f"{k} {v}" for k, v in contact_out["violations"].items() if k not in ("total", "rel", "within"))),
                dict(name="within", value=float(contact_out["violations"].get("within", 0.0)), unit="-",
                     note=f"largest condition left relative to the scale of the pass (tensile multiplier / largest pressure, penetration / largest displacement, bearing alike); the iteration stops below {ACTIVE_TOL:g}"),
            ]
        elif nonlinear:
            extra += [dict(name="passes", value=float(passes), unit="-", note="active-set passes of the compression-only bearing" + (f" ({changes['total']} conditions left)" if changes["total"] else ""))]
        if pres is None:
            scalars = [
                dict(name="F", value=F / 1000, unit="kN", note="resultant of the applied load" + (", self-weight included" if F_G is not None else "")),
            ] + ([dict(name="F_G", value=F_G / 1000, unit="kN", note="self-weight part of F")] if F_G is not None else []) + [
                dict(name="w", value=w, unit="mm", note="largest downward deflection"),
                dict(name="K_0", value=(F / 1000) / w if w > 0 else float("nan"), unit="kN/mm", note="initial stiffness F/w"),
                dict(name="sigma_1,max", value=s1max, unit="MPa", note="largest principal stress"),
                dict(name="F_cr", value=(F / 1000) * mat["f_ct"] / s1max if s1max > 0 else float("nan"), unit="kN",
                     note="cracking-load estimate F f_ct/sigma_1,max"),
                dict(name="sum R_z", value=float(R[2]) / 1000, unit="kN", note="sum of the vertical reactions (fixed dofs, tie forces they carry included)"),
                dict(name="equilibrium", value=float(np.linalg.norm(R + Ftot)) / F_ref, unit="-",
                     note="|sum R + sum F| / |F|"),
                dict(name="moment", value=float(np.linalg.norm(M_R + M_f)) / (F_ref * L_a), unit="-",
                     note="|sum x × R + sum x × F| / (|F| L), moments about the origin, L the size of the assembly"),
                dict(name="residual", value=float(res), unit="-", note="|K_r u_r - f_r| / |f_r|"),
                dict(name="symmetry", value=sym, unit="-", note="max |K_r - K_r^T| / max |K_r|"),
            ]
        elif combined:
            scalars = [
                dict(name="F", value=F / 1000, unit="kN", note="resultant of the force the imposed displacement needs in the combined state with the self-weight"),
                dict(name="u_imp", value=u_imp, unit="mm", note="imposed displacement as prescribed (no scaling: the state with the contact is not proportional)"),
                dict(name="w", value=w, unit="mm", note="largest downward deflection"),
                dict(name="K_0", value=K_tan / 1000, unit="kN/mm", note="force per imposed displacement of the combined state (secant, self-weight included)"),
                dict(name="sigma_1,max", value=s1max, unit="MPa", note="largest principal stress of the combined state"),
                dict(name="lambda_cr", value=float("nan"), unit="-", note="not available: under a unilateral contact or bearing the state with the self-weight does not scale"),
                dict(name="sum R_z", value=float(R[2]) / 1000, unit="kN", note="sum of the vertical reactions of the supports"),
                dict(name="equilibrium", value=float(np.linalg.norm(R + Fj + Ftot)) / max(F, 1e-30), unit="-",
                     note="|sum R + F_imposed + sum F| / |F|"),
                dict(name="moment", value=float(np.linalg.norm(M_R + M_f)) / max(F * L_a, 1e-30), unit="-",
                     note="|sum x × R + sum x × F_imposed + sum x × F| / (|F| L), moments about the origin"),
                dict(name="residual", value=float(res), unit="-", note="|K_r u_r - f_r| / |f_r|"),
                dict(name="symmetry", value=sym, unit="-", note="max |K_r - K_r^T| / max |K_r|"),
            ]
        else:
            scaled = lam != 1.0
            scalars = [
                dict(name="F", value=F / 1000, unit="kN", note="resultant of the force the imposed displacement needs" + (" at first cracking" if scaled else "")),
                dict(name="u_imp", value=u_imp, unit="mm", note="imposed displacement" + (" at first cracking (prescribed value times lambda_cr)" if scaled else " as prescribed")),
                dict(name="w", value=w, unit="mm", note="largest downward deflection"),
                dict(name="K_0", value=K_tan / 1000, unit="kN/mm", note="stiffness of the imposed displacement, force per imposed displacement (self-weight apart)"),
                dict(name="sigma_1,max", value=s1max, unit="MPa", note="largest principal stress" + (" = f_ct of the material record" if scaled else "")),
                dict(name="lambda_cr", value=lam if scaled else crack_factor(sig_g, sig_b, mat["f_ct"]), unit="-",
                     note="factor on the prescribed displacement to reach sigma_1,max = f_ct" + (" (applied to this state)" if scaled else " (not applied, scale = none)")),
                dict(name="F_cr", value=(F if scaled else float(np.linalg.norm(Fj_g + crack_factor(sig_g, sig_b, mat["f_ct"]) * Fj_b))) / 1000, unit="kN",
                     note="force at first cracking"),
                dict(name="w_cr", value=(lam if scaled else crack_factor(sig_g, sig_b, mat["f_ct"])) * float(np.linalg.norm(pres["u"])), unit="mm",
                     note="imposed displacement at first cracking"),
                dict(name="sum R_z", value=float(R[2]) / 1000, unit="kN", note="sum of the vertical reactions of the supports"),
                dict(name="equilibrium", value=float(np.linalg.norm(R + Fj + Ftot)) / max(F, 1e-30), unit="-",
                     note="|sum R + F_imposed + sum F| / |F|"),
                dict(name="moment", value=float(np.linalg.norm(M_R + M_f)) / max(F * L_a, 1e-30), unit="-",
                     note="|sum x × R + sum x × F_imposed + sum x × F| / (|F| L), moments about the origin"),
                dict(name="residual", value=float(res), unit="-", note="|K_r u_r - f_r| / |f_r|"),
                dict(name="symmetry", value=sym, unit="-", note="max |K_r - K_r^T| / max |K_r|"),
            ]
        scalars += extra
        eq = next(x["value"] for x in scalars if x["name"] == "equilibrium")
        cases.append(Case(cname, _describe(group, lam, case.get("supports", []), tie, len(bolts)), U[idx], fields, scalars,
                          [_with_points(e, by_index, support=True) for e in case.get("supports", [])],
                          [_with_points(e, by_index) for e in group],
                          tensors={"sig": sig[idx], "eps": eps[idx]},          # u and the tensors are what the record keeps, the fields derive from them
                          bolts=bolt_rows_out, contact=contact_out))
        mom = next(x["value"] for x in scalars if x["name"] == "moment")
        log(f"[{time.time() - t0:5.1f}s] case {cname}: F = {F / 1000:.4g} kN, w = {w:.4g} mm, "
            f"sigma_1,max = {s1max:.4g} MPa, equilibrium {eq:.2e}, moment {mom:.2e}, residual {res:.1e}"
            + (f", lambda_cr = {lam:.4g}" if pres is not None else "") + (f", {passes} active-set passes" if nonlinear else "")
            + (f", N_b,max = {b_N['N'] / 1000:.3g} kN, V_b,max = {b_V['V'] / 1000:.3g} kN" if bolts else ""))

    tick(99, "writing the results")
    modules = [dict(index=s["index"], type=s["type"], volume=s["volume"], facets=len(s["faces"]), holes=len(s.get("holes") or [])) for s in solids]
    info = shared["info"]
    mesh_meta = dict(l_e=l_e, hole_size=mesh.hole_size, nodes=int(len(mesh.nodes)), tets=int(len(mesh.tets)), dofs=int(n_total), symmetric=bool(getattr(mesh, "symmetric", False)),
                     retained=info["retained"], tie_rows=info["tie_rows"], holes=len(mesh.holes)) if not is_hex(mesh) else \
        dict(element=getattr(mesh, "element", "HEX20"), mesher="swept", sweep=getattr(mesh, "sweep", "vertical"), tips=getattr(mesh, "tips", "split"), l_e=l_e,
             mesh_profile=getattr(mesh, "profile", {}).get("profile", "default"), l_e_mesh=float(getattr(mesh, "profile", {}).get("l_e", l_e)), layers=int(mesh.n_layers), n_gauss=int(mesh.n_gauss), hole_size=mesh.hole_size, nodes=int(len(mesh.nodes)),
             elements=int(len(mesh.hexes)), hexes=int(len(mesh.hexes)), dofs=int(n_total), symmetric=False, retained=info["retained"], tie_rows=info["tie_rows"],
             step_wall_slaves=len(step_wall_rows(mesh)) // 3, holes=len(mesh.holes), sj_min=float(mesh.quality["sj_min"]), sj_mean=float(mesh.quality["sj_mean"]),
             n_collapsed=int(mesh.quality["n_collapsed"]))
    element_text = "TET10" if not is_hex(mesh) else f"swept {element_name(mesh)}, {mesh.n_layers} layers"
    meta = dict(mock=False, kind=kind, instructions=instructions, assembly=case.get("assembly", "unit"), tie=tie, bearing=bearing if bolts else None, self_weight=G_always,
                nonlinear=bool(nonlinear), solver=info["solver"],
                design={k: float(getattr(mod, k)) for k in ("a", "b", "c", "e_x", "e_y", "gamma", "h")},
                mesh=mesh_meta,
                bolts=len(bolts),
                model=_model_rows_linear(case, kind, solids, mesh, l_e, n_total, material, tie, bolts, info["solver"], time.time() - t0),
                date=time.strftime("%Y-%m-%d"), name=name, seconds=round(time.time() - t0, 1),
                note=f"linear elastic FE, {element_text}, l_e = {l_e:g} mm" + (f", {len(bolts)} bolts, {tie} interface" if bolts else "") + f", {time.time() - t0:.0f} s")
    results = Results(skin["nodes"], skin["node_module"], skin["tris"], skin["tri_module"], skin["tri_facet"],
                      skin["edges"], modules, [list(p) for p in pairs], cases, mat, meta, mesh_edges=skin["mesh_edges"], bolts=bolts_json(bolts))
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        results.save(out_dir / f"{name}_results.json")
        if write_html:
            from .explorer import export_explorer
            export_explorer(results, out_dir / f"{name}_explorer.html")
        log(f"[{time.time() - t0:5.1f}s] wrote {out_dir / (name + '_results.json')}")
    tick(100, "done")
    results.mesh = mesh                                          # kept for the k3d view (not serialised)
    return results


def crack_factor(sig_g, sig_b, f_ct, lam_max=1e6):
    """Factor lambda on the imposed-displacement stress ``sig_b`` such that the largest
    principal stress of ``sig_g + lambda sig_b`` (self-weight state plus the scaled
    displacement) reaches ``f_ct``: proportional when ``sig_g`` is zero, else by
    bisection (sigma_1,max is convex in lambda).  Returns 0 when the self-weight
    state already cracks, nan when the displacement never raises sigma_1,max."""
    s1 = lambda lam: float(el.principal_and_vm(sig_g + lam * sig_b)[0].max())
    if not np.any(sig_g):
        s = s1(1.0)
        return f_ct / s if s > 0 else float("nan")
    if s1(0.0) >= f_ct:
        return 0.0
    hi = 1.0
    while s1(hi) < f_ct:
        hi *= 2.0
        if hi > lam_max:
            return float("nan")
    lo = hi / 2.0 if hi > 1.0 else 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if s1(mid) < f_ct:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _with_points(entry, by_index, support=False):
    """Copy of a support or load entry with the points its symbols need: the end
    points of its edges, and for a support the corners and the normal of its
    facet (or the normal of the facet an edge is declared with)."""
    from .constraints import edge_normal
    e = dict(entry)
    if "point" in e:                                  # a point on a facet: a zero-length edge (a point in the legend)
        e["edge_points"] = [[list(map(float, e["point"])), list(map(float, e["point"]))]]
        if support and "facet" in e:
            e["normal"] = [float(v) for v in by_index[int(e["module"])]["normals"][int(e["facet"])]]
    elif "line" in e:                                   # a line on a facet: drawn like an edge
        e["edge_points"] = [[list(map(float, e["line"][0])), list(map(float, e["line"][1]))]]
        if support:
            e["normal"] = [float(v) for v in by_index[int(e["module"])]["normals"][int(e["facet"])]]
    elif "edge" in e:
        sol = by_index[int(e["module"])]
        a, b = int(e["edge"][0]), int(e["edge"][1])
        e["edge_points"] = [[sol["X"][a].tolist(), sol["X"][b].tolist()]]
        if support:
            n = sol["normals"][int(e["facet"])] if "facet" in e else edge_normal(sol, a, b)
            e["normal"] = [float(v) for v in n]
    elif support and "facet" in e:
        sol = by_index[int(e["module"])]
        fi = int(e["facet"])
        e["corners"] = sol["X"][sol["faces"][fi]].tolist()
        e["normal"] = [float(v) for v in sol["normals"][fi]]
    if "edges" in e:
        e["edge_points"] = [[by_index[int(m)]["X"][int(a)].tolist(), by_index[int(m)]["X"][int(b)].tolist()] for m, a, b in e["edges"]]
    if "lines" in e:
        e["edge_points"] = e.get("edge_points", []) + [[list(map(float, a)), list(map(float, b))] for _, _, a, b in e["lines"]]
    return e


def describe_supports(supports):
    """One sentence naming the boundary conditions: the facets and edges fixed, grouped by direction set."""
    if not supports:
        return "no supports"
    groups = {}
    for s in supports:
        groups.setdefault(("line" if "line" in s else "edge" if "edge" in s else "facet", tuple(s.get("directions", ["x", "y", "n"]))), []).append(s)
    parts = []
    for (kind, dirs), ss in groups.items():
        if kind == "facet":
            by_f = {}
            for s in ss:
                by_f.setdefault(int(s["facet"]), []).append(int(s["module"]))
            items = ", ".join(f"facet {f} of module{'s' if len(ms) > 1 else ''} {', '.join(map(str, sorted(ms)))}" for f, ms in sorted(by_f.items()))
        elif kind == "line":
            items = ", ".join(f"line on facet {int(s['facet'])} of module {int(s['module'])}" for s in ss)
        else:
            items = ", ".join(f"edge {int(s['edge'][0])}–{int(s['edge'][1])} of module {int(s['module'])}"
                              + (f" (n of facet {int(s['facet'])})" if "facet" in s and "n" in dirs else "") for s in ss)
        parts.append(f"{items} fixed in {', '.join(dirs)}")
    return "supports: " + "; ".join(parts)


def _describe(group, lam=1.0, supports=None, tie=None, n_bolts=0):
    """Description of a load case: the loads it sums, the boundary conditions it stands on, the interface and the bolts."""
    parts = []
    for e in group:
        t = e["type"]
        if t == "pretension":
            parts.append(f"pretension F_p = {float(e['F_p']) / 1000:.3g} kN per shank" + (f" (initial force F_0 = {float(e['F_0']) / 1000:.3g} kN)" if "F_0" in e else ""))
        elif t == "displacement":
            dirs = e.get("directions") or [d for d, v in zip("xyz", e["u"]) if abs(v) > 0] or ["z"]
            on = ", ".join(x for x in (f"{len(e.get('facets', []))} facets" if e.get("facets") else "", f"{len(e.get('edges', []))} edges" if e.get("edges") else "", f"{len(e.get('lines', []))} lines" if e.get("lines") else "") if x)
            parts.append(f"imposed displacement u = {e['u']} mm in {', '.join(dirs)} on {on}"
                         + (f", state scaled by lambda_cr = {lam:.4g} to sigma_1,max = f_ct" if lam != 1.0 else ""))
        elif t == "plan_load":
            parts.append(f"plan load q = {float(e['q']) * 1000:.3g} kN/m² on {len(e['facets'])} facets")
        elif t == "pressure":
            parts.append(f"pressure p = {float(e['p']):.3g} MPa on {len(e['facets'])} facets")
        elif t == "traction":
            parts.append(f"traction {e['p']} MPa on {len(e['facets'])} facets")
        elif t == "edge_load":
            parts.append(f"edge load {e['q']} N/mm on {len(e.get('edges', [])) + len(e.get('lines', []))} edges and lines")
        elif t == "self_weight":
            parts.append("self-weight")
        if e.get("with_self_weight") and t != "self_weight":
            parts[-1] += " with self-weight"
    others = [p for p in parts if p != "self-weight"]
    text = "load: " + (", ".join(others) + (" with the self-weight" if "self-weight" in parts else "") if others else "self-weight alone")
    if supports is not None:
        text += ". " + describe_supports(supports) + "."
    if n_bolts:
        text += (f" {n_bolts} bolts as fastening points (shank beam, bearing on the hole wall, head on the annulus); interfaces "
                 + ("frictionless unilateral contact (pressure only, no penetration)." if tie == "contact" else f"bonded ({tie})."))
    return text



def _model_rows_linear(case, kind, solids, mesh, l_e, n_dofs, material, tie, bolts, solver, seconds):
    """The side table of the explorer for a linear run (results.model_rows)."""
    from .material import _inputs
    from .results import describe_geometry, describe_supports_loads, model_rows
    c, r = _inputs(material)
    conc = f"linear elastic, isotropic: E {c['E_c']:g} MPa, ν {c['nu_c']:g}" + (f"; cracking estimate at f_ct {c['f_ct']:g} MPa" if c.get("f_ct") else "")
    reinf = (f"smeared by the rule of mixtures per module: warp {r['A_warp']:g} mm², weft {r['A_weft']:g} mm² per roving, grid {r['l_x']:g} × {r['l_y']:g} mm, "
             f"{r['n_layers']} layer(s), E_r {r['E_r']:g} MPa") if r["include"] else "not included (plain concrete)"
    inter = ("" if len(solids) == 1 else {"nts": "bonded, node to surface ties", "mortar": "bonded, mortar ties", "contact": "frictionless unilateral contact (active set)"}.get(tie, tie)
             + (f"; {len(bolts)} bolts: two fastening points each, rigid-motion coupling to the hole wall and the head, Timoshenko shank" if bolts else ""))
    if is_hex(mesh):
        n = int(mesh.n_gauss)
        elements = (f"swept {element_name(mesh)}, twenty-node hexahedra, {n}x{n}x{n} Gauss rule{' (reduced)' if n == 2 else ''}, {mesh.n_layers} layers through "
                    f"the thickness, l_e {l_e:g} mm: {len(mesh.nodes)} nodes, {len(mesh.hexes)} elements, {n_dofs} dofs; scaled Jacobian min "
                    f"{mesh.quality['sj_min']:.2f}, mean {mesh.quality['sj_mean']:.2f}; {len(step_wall_rows(mesh)) // 3} step-wall nodes tied")
    else:
        elements = f"TET10, 4-point Gauss rule, l_e {l_e:g} mm: {len(mesh.nodes)} nodes, {len(mesh.tets)} elements, {n_dofs} dofs"
    return model_rows(describe_geometry(kind, case.get("assembly", "unit"), case.get("web"), len(solids)),
                      elements,
                      conc, reinf, inter, describe_supports_loads(case), solver, None, seconds)

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="run one case (JSON) and write results + explorer page")
    ap.add_argument("case")
    ap.add_argument("-o", "--out", default="outputs")
    a = ap.parse_args(argv)
    run_case(a.case, a.out)


if __name__ == "__main__":
    main()
