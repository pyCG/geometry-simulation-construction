"""Results schema: what the solver writes and the explorer reads.

One ``Results`` object holds the outer skin of the assembly (nodes, triangles,
facet edges, module and facet tags), the interface pairs, the material, and
one ``Case`` per load case with the nodal displacements, nodal scalar fields,
the scalars of the case (resultant, deflection, stiffness, cracking-load
estimate, equilibrium checks) and the support and load definitions.  It is
saved as one JSON file, arrays as lists, so that the explorer can embed it
unchanged.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def _arr(x, dtype=float):
    return np.asarray(x, dtype=dtype)


def _sig(x, digits=5):
    """Round to ``digits`` significant figures, as a nested list (compact JSON)."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(x == 0, 1.0, 10.0 ** np.floor(np.log10(np.abs(x))))
    return (np.round(x / mag, digits - 1) * mag).tolist()


@dataclass
class Case:
    name: str
    description: str
    u: np.ndarray                              # (N, 3) nodal displacements [mm]
    fields: dict = field(default_factory=dict)  # name -> {"values": (N,), "unit", "signed", "label"}
    scalars: list = field(default_factory=list)  # [{"name", "value", "unit", "note"}]
    supports: list = field(default_factory=list)  # [{"module", "facet", "directions", ...}]
    loads: list = field(default_factory=list)     # [{"type", ...}]
    tensors: dict = field(default_factory=dict)   # "sig", "eps": (N, 6) Voigt at the skin nodes; the fields derive from them and from u
    bolts: list = field(default_factory=list)     # per bolt: N, V, M, stresses, factor, per-plate bearing and head pressures
    contact: dict = field(default_factory=dict)   # active set of the case: closed and open nodes, pressures, gaps, slip, passes

    def to_dict(self):
        """The record stores u and the two tensors (four significant digits); the nine
        nodal fields are derived from them on load, here and in the explorer, so
        they are written only for a case without tensors (mock results)."""
        out = dict(name=self.name, description=self.description, u=_sig(self.u, 4), scalars=self.scalars, supports=self.supports, loads=self.loads,
                   tensors={k: _sig(_arr(v), 4) for k, v in self.tensors.items()}, bolts=self.bolts, contact=self.contact)
        if not (self.tensors.get("sig") is not None and self.tensors.get("eps") is not None):
            out["fields"] = {k: dict(v, values=_sig(_arr(v["values"]), 4)) for k, v in self.fields.items()}
        return out

    @classmethod
    def from_dict(cls, d):
        tensors = {k: _arr(v) for k, v in d.get("tensors", {}).items()}
        fields = {k: dict(v, values=_arr(v["values"])) for k, v in d.get("fields", {}).items()}
        u = _arr(d["u"])
        if not fields and tensors.get("sig") is not None and tensors.get("eps") is not None:
            fields = fields_from(u, tensors["sig"], tensors["eps"])
        return cls(d["name"], d.get("description", ""), u, fields, d.get("scalars", []), d.get("supports", []), d.get("loads", []), tensors,
                   d.get("bolts", []), d.get("contact", {}))


def fields_from(U, sig, eps):
    """The eleven nodal fields of a case from its displacements and tensors: u_x, u_y, u_z,
    |u|, the principal and von Mises stresses, the principal strains in permille."""
    from .elements import principal_and_vm, principal_strains
    sig, eps = np.asarray(sig, dtype=float), np.asarray(eps, dtype=float)
    s1, s3, vm = principal_and_vm(sig)
    e1, e3 = principal_strains(eps)
    U = np.asarray(U, dtype=float)
    return {
        "u_x": dict(values=U[:, 0], unit="mm", signed=True, label="displacement u_x"),
        "u_y": dict(values=U[:, 1], unit="mm", signed=True, label="displacement u_y"),
        "u_z": dict(values=U[:, 2], unit="mm", signed=True, label="displacement u_z"),
        "|u|": dict(values=np.linalg.norm(U, axis=1), unit="mm", signed=False, label="total displacement |u|"),
        "sigma_1": dict(values=s1, unit="MPa", signed=True, label="largest principal stress σ₁"),
        "sigma_2": dict(values=sig[:, :3].sum(1) - s1 - s3, unit="MPa", signed=True, label="middle principal stress σ₂"),
        "sigma_3": dict(values=s3, unit="MPa", signed=True, label="smallest principal stress σ₃"),
        "sigma_vM": dict(values=vm, unit="MPa", signed=False, label="von Mises stress σᵥᴹ"),
        "eps_1": dict(values=1000 * e1, unit="‰", signed=True, label="largest principal strain ε₁"),
        "eps_2": dict(values=1000 * (eps[:, :3].sum(1) - e1 - e3), unit="‰", signed=True, label="middle principal strain ε₂"),
        "eps_3": dict(values=1000 * e3, unit="‰", signed=True, label="smallest principal strain ε₃"),
    }


@dataclass
class Results:
    nodes: np.ndarray          # (N, 3) [mm]
    node_module: np.ndarray    # (N,)
    tris: np.ndarray           # (T, 3) outward winding
    tri_module: np.ndarray     # (T,)
    tri_facet: np.ndarray      # (T,)
    edges: np.ndarray          # (E, 2) facet polygon edges
    modules: list              # [{"index", "type"}]
    interfaces: list           # [[i, fi, j, fj], ...]
    cases: list                # [Case]
    material: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    mesh_edges: np.ndarray = None   # (M, 2) element edges of the skin (corner to mid-edge node), the mesh as it is
    bolts: list = field(default_factory=list)   # bolt geometry: axis points, radii, modules, the pair crossed

    def to_dict(self):
        return dict(nodes=np.round(self.nodes, 3).tolist(), node_module=_arr(self.node_module, int).tolist(),
                    tris=_arr(self.tris, int).tolist(), tri_module=_arr(self.tri_module, int).tolist(),
                    tri_facet=_arr(self.tri_facet, int).tolist(), edges=_arr(self.edges, int).tolist(),
                    mesh_edges=_arr(self.mesh_edges, int).tolist() if self.mesh_edges is not None else [],
                    modules=self.modules, interfaces=[list(map(int, p)) for p in self.interfaces],
                    cases=[c.to_dict() for c in self.cases], material=self.material, meta=self.meta, bolts=self.bolts)

    @classmethod
    def from_dict(cls, d):
        return cls(_arr(d["nodes"]), _arr(d["node_module"], int), _arr(d["tris"], int), _arr(d["tri_module"], int),
                   _arr(d["tri_facet"], int), _arr(d["edges"], int), d["modules"], d.get("interfaces", []),
                   [Case.from_dict(c) for c in d["cases"]], d.get("material", {}), d.get("meta", {}),
                   _arr(d["mesh_edges"], int) if d.get("mesh_edges") else None, d.get("bolts", []))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return Path(path)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


SOLVER_NAMES = {"cholmod": "direct, supernodal Cholesky (CHOLMOD)", "cholesky": "direct, supernodal Cholesky (CHOLMOD)",
                "amg": "conjugate gradients with smoothed-aggregation multigrid (pyamg)", "superlu": "direct LU (SuperLU)", "lu": "direct LU (SuperLU)"}


def model_rows(geometry, elements, concrete, reinforcement, interfaces, supports_loads, linear_solver, iteration=None, time_s=None):
    """The rows of the side table *Model and solver* of the explorer: [(quantity, value)], plain text.
    geometry: what was modelled; elements: element type, mesh size, nodes, dofs; concrete: the law and its constants;
    reinforcement: smeared or embedded, with areas and E_r; interfaces: ties or contact; supports_loads: one line;
    linear_solver: the solver of K u = f (a key of SOLVER_NAMES or text); iteration: the nonlinear scheme, None when linear."""
    rows = [("geometry", geometry), ("elements", elements), ("concrete", concrete), ("reinforcement", reinforcement)]
    if interfaces:
        rows.append(("interfaces", interfaces))
    rows += [("supports and loads", supports_loads), ("analysis", iteration or "linear static, one solution per load case"),
             ("linear solver", SOLVER_NAMES.get(str(linear_solver).lower(), str(linear_solver)))]
    if time_s is not None:
        rows.append(("computed in", "%dh%02dm%02ds" % (time_s // 3600, time_s % 3600 // 60, time_s % 60)))
    return [[k, v] for k, v in rows]


def describe_geometry(kind, assembly, web=None, n_modules=1):
    single = isinstance(assembly, list) and not assembly
    g = f"{kind}, " + ("single module" if single else f"{assembly['n_x']} × {assembly['n_y']} units" if isinstance(assembly, dict) else "assembly unit")
    g += f", {n_modules} solids" if n_modules > 1 else ""
    if web and (web.get("t_xz") or web.get("t_yz")):
        g += ", web " + " + ".join(f"{t:g} mm along {d}" for d, t in (("x", web.get("t_xz") or 0), ("y", web.get("t_yz") or 0)) if t) + (f", top z {web['z_top']:g} mm" if web.get("z_top") is not None else "")
    return g


def describe_supports_loads(case):
    sup = case.get("supports") or []
    dirs = sorted({",".join(s.get("directions", [])) for s in sup})
    loads = []
    for L in case.get("loads") or []:
        if L.get("type") == "displacement":
            on = [f"{len(L[k])} {k}" for k in ("facets", "edges", "lines") if L.get(k)]
            loads.append(f"imposed u = {L.get('u')} mm on " + ", ".join(on))
        elif L.get("type") != "self_weight":
            loads.append(L.get("type", "load"))
    return f"{len(sup)} supports ({'; '.join(dirs)})" + ("; " + "; ".join(loads) if loads else "") + ("; self-weight" if case.get("self_weight", True) else "")
