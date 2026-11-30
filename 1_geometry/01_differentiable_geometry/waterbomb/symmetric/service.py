"""
Framework-agnostic service layer for web deployment.

Everything a Streamlit page, FastAPI endpoint, or Django view needs is a
plain function taking/returning JSON-ready values; no web framework is
imported here. See examples/ for one thin wrapper per framework.

    from waterbomb.service import build, geometry, param_schema

    wb = build({"a": 150, "gamma": 0.6})       # validated + computed
    mesh = geometry(wb, stage="TMSEB")         # {"vertices": .., "polygons": ..}
"""
import numpy as np

from .module import WaterbombModule

#: name -> (default, unit, description). The single source of truth for
#: auto-generating UI forms and API validation; order = display order.
PARAM_SCHEMA = {
    "a":       (150.0, "mm",  "half module width (x)"),
    "b":       (400.0, "mm",  "half module length (y)"),
    "c":       (100.0, "mm",  "flank width"),
    "e_x":     (40.0,  "mm",  "hub half width (x)"),
    "e_y":     (20.0,  "mm",  "hub half depth (y)"),
    "gamma":   (0.524, "rad", "fold angle (pi/2 = flat)"),
    "h":       (15.0,  "mm",  "extrusion thickness (vertical)"),
    "s_width": (12.7,  "mm",  "slit width (x)"),
    "s_depth": (28.0,  "mm",  "slit depth (y)"),
    "e_b":     (20.0,  "mm",  "bolt edge distance"),
    "d_b":     (12.0,  "mm",  "bolt shaft diameter"),
}

STAGES = ("TM", "TMS", "TMSE", "TMSEB")


def default_params():
    """Fresh dict of the schema defaults."""
    return {k: v[0] for k, (*v,) in PARAM_SCHEMA.items()}


def build(params=None, factor=0.5, layers=False, reinforcement=False,
          **overrides):
    """Construct a module from a parameter dict and run the full compute
    chain (wb.compute.all). Unknown keys raise, so a typo in a request
    fails loudly instead of silently using a default."""
    merged = default_params()
    for src in (params or {}), overrides:
        for k, v in src.items():
            if k not in PARAM_SCHEMA:
                raise ValueError(f"unknown parameter {k!r}; "
                                 f"known: {sorted(PARAM_SCHEMA)}")
            merged[k] = float(v)
    wb = WaterbombModule(**merged)
    wb.compute.all(factor=factor, layers=layers, reinforcement=reinforcement)
    return wb


def geometry(wb, stage="TMSEB"):
    """JSON-ready geometry of a computed stage: vertex coordinates and
    polygon vertex-index lists (what a three.js / plotly / vtk front end
    consumes)."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    X = np.asarray(getattr(wb, f"X_ur_{stage}"), dtype=float)
    polys = getattr(wb, f"I_ur_SURFACES_{stage}")
    return {
        "stage": stage,
        "n_vertices": int(len(X)),
        "vertices": X.tolist(),
        "polygons": [list(map(int, p)) for p in polys],
    }


def mesh_json(params=None, stage="TMSEB", **overrides):
    """One-shot endpoint body: build a module and return its geometry."""
    wb = build(params, **overrides)
    out = geometry(wb, stage=stage)
    out["params"] = {k: getattr(wb, k) for k in PARAM_SCHEMA}
    return out
