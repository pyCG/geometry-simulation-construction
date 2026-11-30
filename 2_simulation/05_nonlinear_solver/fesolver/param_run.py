"""A nonlinear run of a design p through the fixed-topology mesh X(p) (fesolver/param_mesh.py) and the frozen roving pieces
(fesolver/param_rovings.py), for the design sensitivities (user, 29 Nov 2026: "use it", "it should be already integrated in the
workflow").

What it does, in plain words
  The case gets the key "parametric" = {"topology": <npz of param_mesh.topology + param_rovings.freeze>, "p": {...}, "coupling":
  "none" | "flat"}. run_param(case) runs fesolver.nlrun.run_nl on it with two things replaced for the time of the run:
    - the mesh: run.mesh_case meshes with the recorded interval counts of the base design (param_mesh.mesh_at), so the element
      array is the base one, node for node; only the node positions move with p;
    - the rovings: hex_embed.host_pieces returns the base pieces (host element, local coordinates xi of both ends, area, warp or
      weft) with their ends moved as the mesh moves (param_rovings.pieces_at), so the piece count and the hosts stay.
  The support and load lines follow their facets (param_mesh writes them as places on the facets, geometry.follow_lines).
  nonlinear.py is not touched (another agent works on it): the two replacements are put in for the run and taken out after it.
  At p = p0 both replacements return exactly what the free path returns, so the base run is the run of before, bit for bit.

    python -m fesolver.param_run <case.json> --out simulations      (from 10_Modeling; the case carries "parametric")
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_CASE = ROOT / "outputs" / "tailored_campaign" / "cases" / "tailoredcamp_wb10q_le40_dc.json"


# ─── the base design: the WB1.0 module quarter as a flat module ─────────────────────────────────────────────────────

def base_case(path=BASE_CASE, name="sens_wb10q_le40_p0"):
    """The base case of the sensitivity study: the tailored WB1.0 module quarter (l_e 40, tol 5 %) with c = c_flat(a, gamma)
    (geometry.flat_c; WB1.0 c 161.25 against c_flat 161.235: the swept mesher needs the end walls vertical, and the flat rule
    keeps them so when a and gamma change). The support and load lines are written as places on their facets at the case's
    own design (param_mesh._attach_lines) before c is moved, so they follow the facets."""
    from .geometry import flat_c
    from .param_mesh import _attach_lines, _solids_at
    case = json.loads(Path(path).read_text())
    _, solids = _solids_at(case)                     # snaps the lines onto their facets at the case's own c
    _attach_lines(case, solids)
    p = case["parameters"]
    case["parameters"] = dict(p, c=float(flat_c(float(p["a"]), float(p["gamma"]))))
    case["name"] = name
    case["note"] = (case.get("note", "") + " Design sensitivities (user, 29 Nov 2026: \"use it\"): the flat module, "
                    "c = c_flat(a, gamma).").strip()
    return case


def nl_solids(case):
    """The solids exactly as fesolver.nlrun.run_nl builds them (the module with the textile keys of "material")."""
    from .geometry import apply_lines, build_module, resolve_instructions
    from .real_assembly import case_solids
    case = copy.deepcopy(case)
    material = dict(case.get("material") or {})
    mod = build_module({**(case.get("parameters") or {}), **{k: material[k] for k in ("l_x", "l_y", "n_layers") if k in material}})
    instructions = resolve_instructions(case.get("assembly", case.get("instructions", "unit")))
    solids = apply_lines(case_solids(case, mod, case.get("kind", "TMSE"), instructions)[0], case)
    return mod, solids, case


def nl_mesh(case, counts=None):
    """The mesh fesolver.nlrun.run_nl builds for the case (run.mesh_case on nl_solids)."""
    from .run import mesh_case
    mod, solids, case = nl_solids(case)
    return mesh_case(case, solids, float(case.get("mesh_size", mod.h)), counts=counts)


# ─── a design p of the base case ─────────────────────────────────────────────────────────────────────────────────────

def design_case(base, p, coupling="none", name=None):
    """The case of the design p (a dict of some of param_mesh.PARAMS, or an array of all) on the frozen topology of ``base``:
    the base case with the parameters of p (c moved by the flat rule with coupling "flat") and the key "parametric" =
    {"p0": base parameters, "coupling": coupling}, which makes run_nl mesh it with the base topology (run_param)."""
    from . import param_mesh as pm
    base = copy.deepcopy(base)
    base.pop("parametric", None)
    p0 = pm.params_of(base)
    q = p0.copy()
    for k, v in (p.items() if isinstance(p, dict) else zip(pm.PARAMS, np.asarray(p, float))):
        q[pm.PARAMS.index(k)] = float(v)
    q = pm.coupled(dict(p0=p0), q, coupling)
    c = dict(base, parameters=dict(base["parameters"], **dict(zip(pm.PARAMS, (float(v) for v in q)))))
    c["parametric"] = dict(p0=dict(zip(pm.PARAMS, (float(v) for v in p0))), coupling=coupling)
    if name:
        c["name"] = name
    return c


def base_of(case):
    """The base case of a case with "parametric": the same case at the base parameters p0, without the key."""
    b = copy.deepcopy(case)
    spec = b.pop("parametric")
    b["parameters"] = dict(b["parameters"], **{k: float(v) for k, v in spec["p0"].items()})
    return b


_CACHE = {}
ACTIVE = [0]            # > 0 inside parametric(): nlrun.run_nl then runs the case as it is (its hook does not hand it here again)


def frozen_of(base):
    """(topology, Frozen rovings) of the base case, cached in the process by the base case's JSON."""
    from . import param_mesh as pm
    from .nlrun import case_bars, roving_bars
    from .param_rovings import freeze
    key = json.dumps(base, sort_keys=True, default=str)
    if key not in _CACHE:
        topo = pm.topology(base)
        m = topo["mesh"]
        _, solids, _ = nl_solids(base)
        an = dict(base["analysis"])
        bars = case_bars(base) or roving_bars(solids, an)
        # run_nl builds Reinforcement with its default tie "quadratic": host_pieces(..., quadratic=True) on Hex20/Hex27
        fr = freeze(np.asarray(m.nodes, float), np.asarray(m.hexes), bars, float(an.get("piece", 10.0)), quadratic=True)
        _CACHE.clear()
        _CACHE[key] = (topo, fr)
    return _CACHE[key]


@contextlib.contextmanager
def parametric(case):
    """Within the block, run.mesh_case meshes with the base topology of ``case`` (its "parametric" key) and
    hex_embed.host_pieces returns the frozen base pieces on the moved mesh; both are put back after the block."""
    from . import hex_embed, param_mesh as pm, run
    from .swept_mesh import PlanChanged
    base = base_of(case)
    topo, fr = frozen_of(base)
    base_counts = {int(r["module"]): dict(arrangement=r["arrangement"], counts=r["counts"], spokes=r["spokes"]) for r in topo["parts"]}
    orig_mesh, orig_pieces = run.mesh_case, hex_embed.host_pieces
    used = dict(mesh=0, pieces=0)

    def mesh_case(c, solids, l_e, tick=None, counts=None):
        if run.case_element(c) != topo["element"] or counts is not None:     # the TET10 bands of nlrun.bands_of, or counts given
            return orig_mesh(c, solids, l_e, tick=tick, counts=counts)
        if pm._solid_signature(solids) != topo["solids"]:
            raise pm.TopologyLost("the facets of the solid changed (another vertex or facet structure)", "solid")
        try:
            m = orig_mesh(c, solids, l_e, tick=tick, counts=base_counts)
        except PlanChanged as e:
            raise pm.TopologyLost(str(e), e.reason) from e
        if not pm.same_topology(m, topo):
            raise pm.TopologyLost(f"the element array differs from the base ({len(m.nodes)} nodes, {len(m.hexes)} elements "
                                  f"against {topo['n_nodes']}, {len(topo['hexes'])})", "connectivity")
        used["mesh"] += 1
        return m

    def host_pieces(nodes, hexes, bars, step, quadratic=True, **kw):
        used["pieces"] += 1
        return fr.pieces_at(nodes, hexes, step, quadratic)

    run.mesh_case, hex_embed.host_pieces = mesh_case, host_pieces
    ACTIVE[0] += 1
    try:
        yield dict(topo=topo, frozen=fr, used=used)
    finally:
        ACTIVE[0] -= 1
        run.mesh_case, hex_embed.host_pieces = orig_mesh, orig_pieces


def run_param(case, out_dir, progress=None, verbose=True):
    """fesolver.nlrun.run_nl on a case with "parametric": the mesh of the base topology, the frozen rovings."""
    from .nlrun import run_nl
    from .run import load_case
    case = load_case(case)
    with parametric(case) as ctx:
        name = run_nl(case, out_dir, progress=progress, verbose=verbose)
    if ctx["used"]["mesh"] < 1 or ctx["used"]["pieces"] < 1:
        raise RuntimeError(f"param_run: the run did not go through the frozen mesh and rovings ({ctx['used']})")
    return name


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fesolver.param_run")
    ap.add_argument("case")
    ap.add_argument("--out", default="simulations")
    a = ap.parse_args(argv)
    print("run:", run_param(a.case, a.out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
