"""Tailored mesh of the waterbomb (10_JP_TailoredMesh), increment 1: the mesh settings derived from the design itself.

The case key ``mesh_profile`` chooses it (user, 28 Nov 2026: "I prefer the Hex27", "create and develop a new mesh that suits the
waterbomb module and the NVidia development"); without the key every run meshes as before.

    "mesh_profile": "tailored"

sets, from the module and its textile:
  element   HEX27, the triquadratic Lagrange brick: tensor product (sum factorisation and p-multigrid on the GPU) and Quad9
            faces with positive nodal weights for the matched contact of later increments
  tips      "wedge": the sharp triangle tips meshed as collapsed elements (worst scaled Jacobian 0.42-0.44 on WB1.0 Hex20 at
            l_e 10-40 mm against 0.07-0.12 with "split", outputs/swept_mesh/tips_wedge_linear.py)
  planes    node planes at the textile layers: every roving lies in a plane of nodes (fractions t/h of the layer heights)
  l_e       the element size snapped to a whole multiple k of the roving spacing s = min(l_x, l_y): l_e = k s, so the element
            columns keep the rhythm of the textile (k = round(l_e / s), at least 1)
  layers    element layers through the thickness, at least 2 and at least one per interval between node planes

Keys the case states itself (element, tips, layers) win over the profile, so one of them can be studied alone.
Later increments (planned in 15_GPU_FEM/docs): roving lines as edges of the plan arrangement, the search-free embedding through the
unfolding map, contact facets and bolt O-grids matched through the module map T, the parametric mesh X(p)."""
from __future__ import annotations

PROFILES = ("default", "tailored")


def textile(case):
    """(layer heights [mm] from the lower surface, roving spacing s [mm], h [mm]) of the case's module: the case's parameters, else
    the recorded design point.

    The rule for the layer heights (user, 28 Nov 2026: "do all points"):
      the case gives "layers"     absolute heights [mm], kept as they are at every h
      the case gives "n_layers"   evenly spaced through the case's h, h k / (n + 1)
      from the record             fractions of h: the recorded heights t at the recorded thickness h_rec become t (h / h_rec),
                                  so the node planes follow the textile when h changes (the parametric mesh X(p),
                                  param_mesh.py). At h = h_rec this is t itself, bit for bit (h / h_rec = 1).
    geometry.build_module places the rovings by the same rule (user, 28 Nov 2026: "option a")."""
    from .geometry import MODULE_PARAMS, reinforcement_record
    from waterbomb.symmetric.inputs import module_inputs
    rec = dict(module_inputs())
    rec.update(reinforcement_record())
    # the keys of the reinforcement as the run lays it (nlrun.py: build_module of the parameters with l_x, l_y, n_layers of the
    # material on top): WB1.0 has n_layers 2 in its material, so its rovings lie at h/3 and 2h/3, not at the recorded 7.5 mm
    # (fixed 28 Nov 2026: the node planes of WB1.0 had followed the record, beside its two textile layers)
    material = case.get("material") or {}
    p = {**(case.get("parameters") or {}), **{k: material[k] for k in ("l_x", "l_y", "n_layers") if k in material}}
    h = float(p.get("h", rec["h"]))
    if p.get("layers") is not None:
        layers = [float(t) for t in p["layers"]]
    elif p.get("n_layers") is not None:
        n = int(p["n_layers"])
        layers = [h * k / (n + 1) for k in range(1, n + 1)]
    else:
        scale = h / float(rec["h"])                                   # the recorded layers as fractions of h (28 Nov 2026)
        layers = [float(t) * scale for t in rec.get("layers", [])]
    s = min(float(p.get("l_x", rec["l_x"])), float(p.get("l_y", rec["l_y"])))
    assert all(k in rec for k in MODULE_PARAMS)
    return layers, s, h


def settings(case, l_e):
    """The mesh settings of the case's profile: dict(profile, element, tips, planes, l_e, n_layers, note). The default profile
    returns the case's own keys unchanged (planes empty)."""
    profile = str(case.get("mesh_profile", "default"))
    if profile not in PROFILES:
        raise ValueError(f"mesh_profile {profile!r}: one of {PROFILES}")
    if profile == "default":
        return dict(profile=profile, element=None, tips=case.get("tips", "split"), planes=(), l_e=float(l_e),
                    n_layers=int(case.get("layers", 2)), note="")
    layers, s, h = textile(case)
    k = max(1, round(float(l_e) / s))
    # the element layers through the thickness do not depend on the textile layers (user, 29 Nov 2026: "the number of element
    # across-thickness need to stay independend of the number of reinforcement layers, but you can match the grid in plane"): the
    # case's "layers" (default 2), the rovings embedded as bars at their own heights inside the Hex27 (quadratic through the
    # thickness). The node planes at the textile layers (28 Nov 2026) stay as an option: "textile_planes": true.
    if case.get("textile_planes"):
        planes = tuple(sorted(t / h for t in layers if 0.0 < t < h))
        n_layers = max(int(case.get("layers", 2)), 2, len(planes) + 1)
        how = f"node planes at the textile layers (fractions {', '.join(f'{f:.3f}' for f in planes)})"
    else:
        planes = ()
        n_layers = max(int(case.get("layers", 1)), 1)          # one Hex27 through the thickness (user, 29 Nov 2026: "i want one
                                                               # element along the thickness"); the case's "layers" wins
        how = "the rovings embedded at their own heights"
    note = (f"tailored mesh: Hex27, wedge tips, textile layers {', '.join(f'{t:g}' for t in layers)} mm with {how}, "
            f"l_e {float(l_e):g} -> {k} x {s:g} = {k * s:g} mm (the roving spacing), {n_layers} element layers")
    return dict(profile=profile, element=case.get("element", "HEX27"), tips=case.get("tips", "wedge"), planes=planes,
                l_e=k * s, n_layers=n_layers, note=note)
