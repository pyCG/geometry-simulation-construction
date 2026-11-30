"""Case helpers: the example case of the unit assembly and facet selectors (step 4)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geometry import assembly_solids, build_module, resolve_instructions


def top_facets(solids, nz_min=0.9):
    """(module, facet) of every facet whose outward normal points up."""
    return [[s["index"], fi] for s in solids for fi, n in enumerate(s["normals"]) if n[2] > nz_min]


def bottom_facets(solids, h, nz_max=-0.9):
    """(module, facet) of the lowest horizontal facets that face down (within h/2 of the lowest one)."""
    downs = [(c[2], s["index"], fi) for s in solids for fi, (n, c) in enumerate(zip(s["normals"], s["centroids"])) if n[2] < nz_max]
    z_b = min(z for z, _, _ in downs)
    return [[m, f] for z, m, f in downs if z < z_b + 0.5 * h]


def example_case(parameters=None, kind="TMSE", assembly="unit", q=0.005, mesh_size=None, self_weight=True,
                 name=None, tie=None, pretension=None):
    """Plan load ``q`` (N/mm^2) on the top facets, the lowest horizontal facets
    fixed in x, y and n, the self-weight as a permanent action (its own case, in
    every force case, and in ``all``).  ``tie`` defaults to the
    bonded node-to-surface tie for TMS and TMSE and to the frictionless unilateral
    contact for the bolted kinds TMSEB and TMSB; ``pretension`` [N] adds the
    shank preload of a bolted kind."""
    from .geometry import BOLTED
    mod = build_module(parameters)
    solids = assembly_solids(mod, kind, resolve_instructions(assembly))
    loads = [dict(type="plan_load", q=float(q), facets=top_facets(solids))]
    if pretension and kind in BOLTED:
        loads.append(dict(type="pretension", F_p=float(pretension)))
    grid = assembly if isinstance(assembly, dict) else {"n_x": 1, "n_y": 1} if assembly == "unit" else None
    tag = f"{grid['n_x']}x{grid['n_y']}" if grid else "custom"
    return dict(name=name or f"{kind}_{tag}_plan_load", kind=kind,
                parameters={k: float(getattr(mod, k)) for k in ("a", "b", "c", "e_x", "e_y", "gamma", "h")},
                assembly=assembly, mesh_size=float(mesh_size if mesh_size is not None else mod.h),
                tie=tie or ("contact" if kind in BOLTED else "nts"), self_weight=bool(self_weight),
                supports=[dict(module=m, facet=f, directions=["x", "y", "n"]) for m, f in bottom_facets(solids, mod.h)],
                loads=loads)


def save_case(case, path):
    Path(path).write_text(json.dumps(case, indent=1), encoding="utf-8")
    return Path(path)
