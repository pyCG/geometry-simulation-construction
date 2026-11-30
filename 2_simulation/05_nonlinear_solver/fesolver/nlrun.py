"""Nonlinear run of a case of the structural page: Cementitious2 or M7 with the embedded textile, on one module or on an
assembly, bonded (TMSE, TMS) or bolted (TMSEB, TMSB).

The case is the one of ``fesolver.run`` with an ``analysis`` entry::

    "analysis": {"law": "c2" | "m7", "E": 33500, "nu": 0.2, "f_t": 3.45, "f_c": 89.5, "G_F": 1.06,
                 "E_r": 114000, "f_ru": 1592.3, "A_warp": 1.85, "A_weft": 0.67,
                 "n_steps": 30, "rupture": true, "set": "WB2.0-LC3, common", "light": false, "geometry": "linear"}

"geometry": "nonlinear" (user, 18 Nov 2026: "the assembly has large deformations ... implement a geometric nonlinearity ... this should
not be default, the user needs to activate it when he defines the simulation") solves with large displacements and rotations, the
Total Lagrangian formulation of nonlinear.solve(geometry=...): Green-Lagrange strain into the laws, second Piola-Kirchhoff stress
out, the initial-stress matrix, the rovings along their current chords, the interface and bearing rows along the current
normals ("follow_contact": true; off by default, it lost the equilibrium of the WB1.0 quarter from w = 6.5 mm). The strain maps of such a run are Green-Lagrange strains, the stress maps the second Piola-Kirchhoff stress (equal to the
Cauchy stress in the material frame while the strains are small). "linear" (the default) is the small-displacement run of before.

The geometry, the mesh, the supports, the loads and the ties are those of the linear run (``assemble_and_factor`` gives
the null-space matrix T and the particular solution g, u = T q + lam g). The rovings are those the package lays in
every module (the solids' ``X_LR``), embedded as truss pieces. Both laws are made equivalent at the bands of this mesh
(docs/material_equivalence.md), and the solver settings are those of the module campaign: ATENA's implicit stress
update, 4 Gauss points, the secant matrix every iteration, the residual limit 5 %, the best iterate of a step that does
not converge. An imposed displacement is ramped over the steps, the force loads with it, the self-weight is permanent.

A bolted kind (user, 13 Nov 2026: "include the Cem2 and M7, so we can simulate modules and assemblies") keeps the model of the
linear run: the holes in the mesh, every bolt as two fastening points with a Timoshenko shank between them, the overlap of the
plates a frictionless contact, the shank and the head bearing in compression only. The linear run finds the closed part by an
active set, one factorisation per pass. Here the state changes inside the iterations of the laws, so the unilateral conditions
are one-sided springs (nonlinear.Unilateral): a closed node carries kappa times its overlap, an open one nothing, with
kappa = penalty E A / h per node of tributary area A ("penalty" of the analysis, 10 by default). The overlap left is reported
at every step. The pretension is a permanent action, its initial force calibrated on the elastic state as in the linear run.

Every step is saved (<name>_nl_steps.npz, <name>_nl_meta.json), so a run stopped early still gives its results.
<name>_status.json follows the run. export() writes <name>_results.json and the explorer page, one case per step. A light
run (a case of a calibration or of a mesh study) keeps only the curve, in <name>_nl_meta.json.

    python -m fesolver.nlrun <case.json> --out outputs      # from 10_Modeling/
    python -m fesolver.nlrun --export <name> --out outputs  # the results of a stopped run
    python -m fesolver.nlrun <case.json> --bands            # the mean band and the knots of its mesh, as JSON
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "outputs"))              # module_calibration: the equivalent constants of both laws


STOP_AFTER = 8          # a run stops after this many steps in a row without equilibrium (user, 16 Nov 2026: "it can stops and write in the log that the next 7-8 steps did not converged")
NO_EQUILIBRIUM = 0.10   # the residual above which a step holds no equilibrium (as fesolver.curves.CONVERGED and coupon_html.CONVERGED)


def hms(sec):
    sec = int(round(sec)); return "%dh%02dm%02ds" % (sec // 3600, sec % 3600 // 60, sec % 60)


def nl_mod():
    from . import nonlinear
    return nonlinear


def laws_of(an, X, tets, tick=lambda p, m: None, element=None):
    """The law of the analysis, equivalent at the bands of this mesh, and the peak compressive strain eps_c1 at the mean
    band, the crushing limit of both laws. ``element`` "HEX20" for the swept mesh (its bands V^(1/3), nonlinear.element_bands): the
    same calibration set and the same fit, at the bands of that mesh."""
    import module_calibration as mc
    from . import microplane as mpl
    from . import nonlinear as nl
    from .cementitious2 import Cementitious2
    E, nu, f_t, f_c, G_F = (float(an[k]) for k in ("E", "nu", "f_t", "f_c", "G_F"))
    law = an["law"]
    kn = mc.knots(X, tets, element) if element else mc.knots(X, tets)
    hb = mc.mesh_band(X, tets, element) if element else mc.mesh_band(X, tets)
    b_min = float(an.get("band_min") or 0.0)                      # a lower bound of the bands the law is fitted at (27 Nov 2026, MDO_0: the swept
    if b_min > 0.0:                                               # mesh of a module with h_t prisms has sliver cells of band ~0, where the M7 fit
        kn = np.unique(np.maximum(np.asarray(kn, float), b_min))  # fails; they get the law of b_min). Off without the key: every case as before.
        hb = max(float(hb), b_min)
    b_max = float(an.get("band_max") or 0.0)                      # an upper bound (29 Nov 2026, M7 on the one-layer WB1.0 quarter: no M7 fit of the
    if b_max > 0.0:                                               # WB1.0 concrete exists at bands >= 27.8 mm, outputs/material_equivalence.json;
        kn = np.unique(np.minimum(np.asarray(kn, float), b_max))  # the elements above b_max get the constants of b_max and keep their own band in
        hb = min(float(hb), b_max)                                # the crack band scaling, as band_min). Off without the key: every case as before.
    tick(6, "fitting the constants of %s at the bands of this mesh (%.1f to %.1f mm)" % ("M7" if law == "m7" else "the compression", kn[0], kn[-1]))
    mc.prepare(mc.mesh_args(E, f_t, f_c, G_F, law, kn), procs=int(os.environ.get("FESOLVER_FIT_PROCS", 9)))
    q = mc.equivalent(E, f_t, f_c, G_F, hb)
    if q is None or q.get("c2") is None:
        raise ValueError("f_t %g, G_F %g: out of reach of M7 at the mean band %.1f mm" % (f_t, G_F, hb))
    c2 = q["c2"]
    if law == "c2":
        return Cementitious2(E=E, nu=nu, ft=f_t, fc=-f_c, Gf=G_F, wd=-c2["wd"], fc0=-c2["fc0"], eps_cp=-c2["ecp"], band="volume", crush_at="peak"), float(c2["eps_c1"])
        # cracked concrete loses capacity: fc_red (0.45) and crush_kills_tension on, the latter at the compressive peak (user 17 Nov 2026)
    bands = nl.element_bands(X, tets, element)
    f = mc.m7_field(E, f_t, f_c, G_F, np.clip(bands, b_min if b_min > 0.0 else None, b_max if b_max > 0.0 else None) if (b_min > 0.0 or b_max > 0.0) else bands, kn)
    if f is None:
        raise ValueError("f_t %g, G_F %g: out of reach of M7 at a band of this mesh (%.1f to %.1f mm)" % (f_t, G_F, kn[0], kn[-1]))
    return mpl.M7(E=E, nu=nu, fc=f_c, k1=f["k1"], c17=f["c17"], h0=f["h0"]), float(c2["eps_c1"])


def imperfection_field(centres, length, seed):
    """A smooth Gaussian field of zero mean and unit variance at the element centres: independent normal numbers at the centres,
    averaged with the weights exp(-d^2 / (2 length^2)) over the neighbours within 3 length, then scaled to unit variance. The
    smoothing makes the field a property of the module, not of the mesh (white noise per element would change with the mesh)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal(len(centres))
    tree = cKDTree(centres)
    pairs = tree.query_ball_point(centres, 3.0 * length)
    g = np.empty(len(centres))
    for i, nb in enumerate(pairs):
        nb = np.asarray(nb)
        d2 = ((centres[nb] - centres[i]) ** 2).sum(1)
        w = np.exp(-d2 / (2.0 * length ** 2))
        g[i] = (w * z[nb]).sum() / np.sqrt((w ** 2).sum())
    g = (g - g.mean()) / g.std()
    return g


def imperfect(law, X, tets, o):
    """The law with its tensile strength scattered per element (user, 25 Nov 2026: the perfectly symmetric module localises four
    cracks at once at a bifurcation, so a small imperfection lets one crack open first): ft_factor = 1 + cov g, g the smooth
    field of imperfection_field, clipped to 1 +- 3 cov. M7 only (its ft_factor per point, tiled per element by the law call)."""
    import dataclasses
    from . import microplane as mpl
    if not isinstance(law, mpl.M7):
        raise ValueError("analysis.imperfection: implemented for the M7 law (ft_factor); Cementitious2 would need ft_elem")
    cov, length, seed = float(o.get("cov", 0.02)), float(o.get("length", 50.0)), int(o.get("seed", 1))
    centres = np.asarray(X)[np.asarray(tets)].mean(axis=1)
    f = np.clip(1.0 + cov * imperfection_field(centres, length, seed), 1.0 - 3.0 * cov, 1.0 + 3.0 * cov)
    return dataclasses.replace(law, ft_factor=f), dict(cov=cov, length=length, seed=seed, min=float(f.min()), max=float(f.max()),
                                                        mean=float(f.mean()))


def roving_bars(solids, an):
    """The rovings the package lays in every module as (p0, p1, area, direction)."""
    area = dict(warp=float(an["A_warp"]), weft=float(an["A_weft"]))
    bars = []
    for s in solids:
        for per_dir in (s.get("X_LR") or {}).values():
            for d, (Xr, I) in per_dir.items():
                Xr, I = np.asarray(Xr, float), np.asarray(I, int).reshape(-1, 2)
                bars += [(Xr[a], Xr[b], area[d], d) for a, b in I]
    if not bars:
        raise ValueError("the modules have no rovings: set the textile layers and spacings of the case")
    return bars


def case_bars(case):
    """The rovings of a case given one by one (case["bars_file"], an npz of p0, p1 (n, 3), area (n,), weft (n,) bool), as the MDO lays them,
    in place of the package's grid; None without."""
    f = case.get("bars_file")
    if not f:
        return None
    d = np.load(f)
    return [(p, q, float(a), "weft" if w else "warp") for p, q, a, w in zip(d["p0"], d["p1"], d["area"], d["weft"])]


def contact_skip(sysm):
    """(slave node, master body) of every row of the coincident-facet contact, so the proximity contact does not repeat it."""
    out = set()
    for pair, info in (sysm.get("contact_info") or {}).items():
        i, _, j, _ = (int(q) for q in pair)
        master = j if i > j else i                                   # contact_specs: the higher index is the slave
        out.update((int(d["node"]), master) for d in info["nodes"])
    return out


def bonded_bodies(tie, pairs):
    """frozenset({a, b}) of every touching pair that is tied (not in contact)."""
    if tie == "contact":
        return set()
    if isinstance(tie, dict):
        return {frozenset((int(i), int(j))) for i, _, j, _ in pairs if tie.get("%d-%d" % tuple(sorted((int(i), int(j)))), tie.get("default", "nts")) != "contact"}
    return {frozenset((int(i), int(j))) for i, _, j, _ in pairs}


def springs_of(sysm, tie, bearing, kappa_A, n_total, prox=None, facet_contact=True, kappa_contact=None, discrete=None, kappa_bear=None):
    """The unilateral conditions of a bolted assembly as one-sided springs (nonlinear.Unilateral), from the data of the
    linear run (constraints.contact_specs, bolt_specs): the contact of every slave node of the touching pairs,
    overlap = (u_P - sum_c N_c u_c) . n, and the bearing of every wall and head node on its fastening point,
    overlap = (v + theta x r) . d - u_i . d. ``prox`` (constraints.proximity_contact) adds the contact of every two bodies
    that are not bonded, both passes, with its initial gaps. ``kappa_A`` is the stiffness per area, penalty E / h.
    With ``facet_contact`` False the touching facets get no penalty contact: ``prox`` is then the interface of the conforming
    mesh (constraints.interface_contact), with its normal stiffness ``kappa_contact`` [N/mm^3] (K_nn of an ATENA interface).
    ``discrete`` {bolt index: record} (bolt_config model "discrete"): the wall rows of those bolts follow the bending line of the
    shank between its two ends (shank_weights), the head rows stay a rigid disc on the end point; ``kappa_bear`` the stiffness
    per area of the bolt rows (K_nn of the interface) instead of ``kappa_A``."""
    from . import nonlinear as nl
    out = dict(contact=None, bearing=None)
    nodes, v, area, ref, g0 = np.zeros((0, 7), int), np.zeros((0, 7, 3)), np.zeros(0), [], np.zeros(0)
    if facet_contact and (tie == "contact" or isinstance(tie, dict)) and sysm["contact_info"]:      # contact_info holds the contact pairs only (run.pair_mode)
        rows = [(pair, d) for pair, info in sysm["contact_info"].items() for d in info["nodes"]]
        nodes = -np.ones((len(rows), 7), int); v = np.zeros((len(rows), 7, 3))
        for i, (_, d) in enumerate(rows):
            n_s = np.asarray(d["d"], float)
            nodes[i, 0] = d["node"]; v[i, 0] = n_s
            for a, (m, N) in enumerate(zip(d["masters"], d["N"])):
                nodes[i, 1 + a] = m; v[i, 1 + a] = -N * n_s
        area = np.array([d["area"] for _, d in rows]); ref = [tuple(pair) for pair, _ in rows]; g0 = np.zeros(len(rows))
    if prox is not None and len(prox["nodes"]):
        nodes, v = np.vstack([nodes, prox["nodes"]]), np.concatenate([v, prox["v"]])
        area, g0, ref = np.concatenate([area, prox["area"]]), np.concatenate([g0, prox["g0"]]), ref + list(prox["ref"])
    if len(nodes):
        out["contact"] = nl.Unilateral(n_total, nodes, v, (kappa_A if kappa_contact is None else kappa_contact) * area, kind=["contact"] * len(nodes),
                                       area=area, ref=ref, g0=g0)
    if bearing == "unilateral" and sysm["bolt_info"]:
        rows = [(bi, d) for bi in sysm["bolt_info"] for d in bi["info"]["nodes"]]
        nodes = -np.ones((len(rows), 5), int); v = np.zeros((len(rows), 5, 3))
        for i, (bi, d) in enumerate(rows):
            c = np.asarray(d["c"], float)
            b = discrete.get(bi["bolt"]) if discrete else None
            if b is not None and d["kind"] == "wall":            # the shank bears on the wall where it is at that height: its deflection between the two ends
                base0 = bi["base"] - 6 * bi["side"]
                nodes[i] = (d["node"], base0 // 3, base0 // 3 + 1, base0 // 3 + 2, base0 // 3 + 3)
                v[i, 0] = -np.asarray(d["d"], float); v[i, 1:] = shank_weights(b, bi["sets"]["X"][d["node"]], d["d"])
            else:                                               # a rigid section (beam model) or the head / nut, a rigid disc on its annulus
                nodes[i, :3] = (d["node"], bi["base"] // 3, bi["base"] // 3 + 1)        # the six dofs of a fastening point: two nodes of three
                v[i, 0] = -np.asarray(d["d"], float); v[i, 1] = c[:3]; v[i, 2] = (c[3], c[4], 0.0)
        area = np.array([d["area"] for _, d in rows])
        out["bearing"] = nl.Unilateral(n_total, nodes, v, (kappa_A if kappa_bear is None else kappa_bear) * area, kind=[d["kind"] for _, d in rows], area=area,
                                       ref=[(bi["bolt"], bi["module"]) for bi, _ in rows])
    return out


def load_schedule(an):
    """The load factors the run stops at (user, 19 Nov 2026: "add a solver tab in the setup of the simulation, where i can choose
    the solver and load steps and substeps"): ``analysis.load_steps`` = [{end, substeps}, ...], ``end`` the share of the imposed
    displacement (or of the force loads) reached at the end of the load step, in (0, 1], increasing; each load step goes there in
    ``substeps`` equal increments from the end of the one before, and every substep is solved and recorded (the stations of
    nonlinear.solve's ``schedule``). None without load steps: ``n_steps`` equal steps, as before."""
    L = an.get("load_steps")
    if not L:
        return None
    out, a = [], 0.0
    for k, q in enumerate(L):
        b, m = float(q["end"]), int(q.get("substeps", 1))
        if not (a < b <= 1.0 + 1e-12) or m < 1:
            raise ValueError(f"load step {k + 1}: its end {b:g} must lie above the one before ({a:g}) and at most 1, with at least one substep")
        out += list(a + (b - a) * np.arange(1, m + 1) / m); a = b
    if abs(out[-1] - 1.0) > 1e-9:
        raise ValueError(f"the last load step ends at {out[-1]:g} of the load, not at 1")
    out[-1] = 1.0
    return np.asarray(out)


#: the solver options of the Solver tab and their default (the runs before: full Newton-Raphson on the secant, Crisfield's line
#: search, the crack history implicit, the relative residual, no bisection)
SOLVER = dict(method="full", tangent="secant", line_search=True, history="implicit", criteria="residual", bisections=0,
              accel="none", rupture_generations="cascade", stop_factor=10)
#: accel, rupture_generations, stop_factor (25 Nov 2026, convergence study of v10): "anderson" = Anderson acceleration of the secant
#: iteration; "one" = one generation of roving ruptures per step (Reinforcement implicit_rupture=False) instead of the cascade
#: inside the iterations; stop_factor > 0 stops the run after a step whose residual exceeds stop_factor x tol (ATENA's
#: STEP_STOP_RESIDUAL factor, 10 in its deck). The defaults are the runs of before, except stop_factor: 10 since 25 Nov 2026
#: (user: "do all 4 steps then and fix it"), so a run ends at the failure instead of writing steps without equilibrium; 0 = off.
#: the computation options of the Solver tab (20 Nov 2026): each one selects an implementation, the first value is the reference that
#: stays the default. They act through the environment of this process (fe_kernels, eig3 and krylov read it), set by
#: computation_env() before the solver modules are imported.
COMPUTE = dict(kernels=("numba", "warp", "warp-cuda"), eig=("numpy", "closed"), linsolve=("direct", "krylov", "cudss", "gpu-krylov"), mesher=("swept", "swept27", "gmsh"))


def machine_info():
    """Where a run ran (26 Nov 2026, so every timing names its machine): node, CPU, cores, the solver path and the GPU when one is used."""
    import platform
    import subprocess
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip() or cpu
        except Exception:
            pass
    dev = "gpu" if os.environ.get("FE_DEVICE") == "gpu" else "cpu"
    out = dict(node=platform.node(), system=platform.system(), cpu=cpu, cores=os.cpu_count(), device=dev,
               linsolve=os.environ.get("FE_LINSOLVE", "direct"), slurm_job=os.environ.get("SLURM_JOB_ID"))
    if dev == "gpu" or out["linsolve"] in ("cudss", "gpu-krylov"):
        try:
            out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                                        timeout=10).stdout.strip().splitlines()[0]
        except Exception:
            out["gpu"] = None
    return out


def computation_env(an):
    """The environment variables of ``analysis.solver``'s kernels, eig and linsolve; refuses unknown values. The mesher ("gmsh": TET10,
    "swept": Hex20R, 20 Nov 2026) sets no variable: run_nl reads it with the case's own "mesher"."""
    o = {k: v for k, v in (an.get("solver") or {}).items() if k in COMPUTE}          # only what the case states: a case without
    for k, v in o.items():                                                            # these keys leaves the environment as it is
        if v not in COMPUTE[k]:
            raise ValueError(f"analysis.solver.{k} = {v!r}: one of {', '.join(COMPUTE[k])}")
    env = {}
    dev = an.get("device")                                     # the two solver paths (user, 26 Nov 2026: "only on GPU and only on CPU,
    if dev not in (None, "cpu", "gpu"):                        # so when I dont have access to GPU, I can run it on CPU")
        raise ValueError(f"analysis.device = {dev!r}: cpu or gpu")
    if dev == "gpu":                                           # the GPU-only path: law, strains, force, tangent, cuDSS and rovings
        env.update(FE_DEVICE="gpu", FE_LINSOLVE="cudss", FE_WARP_DEVICE="cuda")   # on the device, the env of combo D1 (fesolver/gpu_newton.py, gpu_place.py)
    elif dev == "cpu":                                         # the CPU path: Numba kernels and CHOLMOD, nothing on a GPU
        env.update(FE_DEVICE="cpu", FE_LINSOLVE="direct")
    if "eig" in o:
        env["FE_EIG"] = o["eig"]
    if "linsolve" in o:
        env["FE_LINSOLVE"] = o["linsolve"]
    if "kernels" in o:
        env["FE_KERNELS"] = "fast" if o["kernels"] == "numba" else "warp"
        if o["kernels"] != "numba":
            env["FE_WARP_DEVICE"] = "cuda" if o["kernels"] == "warp-cuda" else "cpu"
    return env


def computation_text(an, mesh_text="swept TET10"):
    o = {"kernels": "warp-cuda" if os.environ.get("FE_KERNELS") == "warp" and os.environ.get("FE_WARP_DEVICE") == "cuda" else
         "warp" if os.environ.get("FE_KERNELS") == "warp" else "numba",
         "eig": os.environ.get("FE_EIG", "numpy"), "linsolve": os.environ.get("FE_LINSOLVE", "direct")}   # what this process runs with
    kern = {"numba": "Numba kernels", "warp": "NVIDIA Warp kernels on the CPU", "warp-cuda": "NVIDIA Warp kernels on the GPU"}[o["kernels"]]
    return (f"{kern}, crack frames {'closed-form 3x3' if o['eig'] == 'closed' else 'NumPy eigh'}, linear solves "
            f"{ {'krylov': 'Newton-Krylov with AMG', 'cudss': 'direct Cholesky on the GPU (cuDSS)', 'gpu-krylov': 'Newton-Krylov on the GPU'}.get(o['linsolve'], 'direct Cholesky')}, mesh {mesh_text}")


def solver_options(an):
    """``analysis.solver`` as the arguments of nonlinear.solve."""
    o = {**SOLVER, **(an.get("solver") or {})}
    if o["method"] not in ("full", "modified") or o["tangent"] not in ("secant", "consistent", "jfnk") or o["history"] not in ("implicit", "implex") \
            or o["criteria"] not in ("residual", "atena") or o["accel"] not in ("none", "anderson") \
            or o["rupture_generations"] not in ("cascade", "one") or float(o["stop_factor"]) < 0:
        raise ValueError(f"analysis.solver {o}: method full/modified, tangent secant/consistent/jfnk, history implicit/implex, criteria residual/atena, "
                         "accel none/anderson, rupture_generations cascade/one, stop_factor >= 0")
    return dict(update_tangent=True if o["method"] == "full" else "step", tangent=o["tangent"], ls="crisfield" if o["line_search"] else None,
                implicit=o["history"] == "implicit", criteria="atena" if o["criteria"] == "atena" else None, substep=int(o["bisections"]),
                accel=None if o["accel"] == "none" else o["accel"], implicit_rupture=o["rupture_generations"] == "cascade",
                stop_factor=float(o["stop_factor"]) or None)


def solver_text(an, n_steps, mesh_text="swept TET10"):
    o = {**SOLVER, **(an.get("solver") or {})}
    L = an.get("load_steps")
    steps = (f"{len(L)} load steps (" + ", ".join(f"to {100 * float(q['end']):g} % in {int(q.get('substeps', 1))}" for q in L) + f"), {n_steps} substeps") if L else f"{n_steps} equal steps"
    tang = "consistent tangent (Jacobian-free Newton-Krylov, GMRES preconditioned by the secant)" if o["tangent"] == "jfnk" else f"{o['tangent']} matrix"
    return (f"{'full' if o['method'] == 'full' else 'modified'} Newton-Raphson on the {tang}, "
            f"{'Crisfield line search' if o['line_search'] else 'no line search'}, crack history {o['history']}, "
            f"{'ATENA criteria' if o['criteria'] == 'atena' else 'relative residual'} {float(an.get('tol', 5e-2)):g}, {int(an.get('max_iter', 40))} iterations, "
            f"{int(o['bisections'])} bisections"
            + (", Anderson acceleration" if o["accel"] == "anderson" else "")
            + (", one generation of roving ruptures per step" if o["rupture_generations"] == "one" else "")
            + (f", stop when a step exceeds {float(o['stop_factor']):g} x the tolerance" if float(o["stop_factor"]) > 0 else "")
            + f"; {steps}; {computation_text(an, mesh_text)}")


def bolt_config(case, bolts, solids):
    """The bolts of a case (user, 19 Nov 2026: "add the bolts discretely with the interface model with the diameter of the bolt
    like the hole, and the head diameter as an input parameter ... the head of the bolt has an interface with the modules and
    you need to consider it for the conforming mesh"): ``case["bolt"]`` = {model, d_b, d_head}.

      model "discrete" (default): the shank is an elastic Timoshenko beam from the head to the nut, its two ends on the outer
            faces (the exits); it bears on the hole wall (d_b = the hole, no clearance) where it is at that height (the wall
            rows follow its bending line, shank_weights), and the head and the nut bear on the annulus r_b <= rho <= d_head / 2
            of the outer faces, a circle the mesh imprints; all rows are interface elements, one-sided, frictionless, K_nn.
      model "beam": the model before (a fastening point at mid-depth of each plate, a rigid section coupled to the whole hole
            wall and the head annulus of its plate, a short Timoshenko shank between the two points); stiffer.

    d_b defaults to the bolt records (M10: 10 mm), d_head to the large washer of ISO 7093 (material.head_diameter: M10 30 mm)
    in the discrete model and to the records' head in the beam model. Sets r_b, r_head of the records, the radius of every
    hole and, in the discrete model, the head circle ``r_head`` of the holes (fesolver.mesh imprints it on the exit facet)."""
    from .material import head_diameter
    cfg = dict(case.get("bolt") or {})
    model = str(cfg.get("model", "discrete"))
    if model not in ("discrete", "beam"):
        raise ValueError(f"bolt.model is 'discrete' or 'beam', not {model!r}")
    if not bolts:
        return dict(model=model, d_b=float(cfg.get("d_b", 10.0)), d_head=float(cfg.get("d_head", head_diameter(cfg.get("d_b", 10.0)))))
    d_b = float(cfg.get("d_b", 2 * bolts[0]["r_b"]))
    d_head = float(cfg.get("d_head", head_diameter(d_b) if model == "discrete" else 2 * bolts[0]["r_head"]))
    if d_head <= d_b:
        raise ValueError(f"bolt.d_head = {d_head:g} mm must exceed the bolt diameter d_b = {d_b:g} mm")
    for b in bolts:
        b["r_b"], b["r_head"] = d_b / 2, d_head / 2
    by_bolt = {b["index"]: b for b in bolts}
    for s in solids:
        for h in s.get("holes") or []:
            if h.get("bolt") is None:
                continue
            h["r"] = d_b / 2
            if model == "discrete":
                h["r_head"] = d_head / 2; h["exit_facet"] = int(by_bolt[h["bolt"]]["exit_facet"][s["index"]])
    return dict(model=model, d_b=d_b, d_head=d_head)


def discrete_shanks(bolts, bolt_mat, mesh=None):
    """The shank of the discrete model: its two fastening points at the exits of the hole (the head on the outer face of the
    reference plate, the nut on the outer face of the placed one), the beam between them over the grip L = |x_nut - x_head|;
    the head rows then refer to the end point of their plate (fesolver.constraints.bolt_specs reads sets["x_P"])."""
    from .constraints import beam_stiffness, lumped_areas
    from .mesh import radial
    for b in bolts:
        for m in (b["ref"], b["new"]):
            S = b["sets"][m]
            S["x_P"] = np.asarray(S["p1"], float).copy()
            if mesh is not None and getattr(mesh, "hole_mesh", None) == "graded":
                # no washer circle in the mesh (hole_mesh "graded", user 29 Nov 2026: "they still have the O around", asked: "Keep hole,
                # no ring"): every face of the exit facet near the hole takes the share of its area inside the annulus r_b <= rho <=
                # r_head (clipped in the plane normal to the axis), so the head bears on the true washer area
                h = mesh.holes[(m, b["hole"][m])]
                T = np.asarray(mesh.facet_tris[(m, b["exit_facet"][m])])
                S["annulus"], S["annulus_area"] = _annulus_clipped(mesh.nodes, T, h, b["r_b"], b["r_head"])
            elif mesh is not None:                                # the annulus is a meshed region now (the circle imprinted): its own triangles, their areas
                h = mesh.holes[(m, b["hole"][m])]
                T = np.asarray(mesh.facet_tris[(m, b["exit_facet"][m])])
                _, rc = radial(mesh.nodes[T[:, :3]].mean(axis=1), h)
                T = T[(rc >= b["r_b"] - 1e-6) & (rc <= b["r_head"] + 1e-6)]
                if len(T):
                    A = lumped_areas(mesh.nodes, T)
                    S["annulus"] = np.array(sorted(A), int); S["annulus_area"] = np.array([A[int(q)] for q in S["annulus"]])
        L = float(np.linalg.norm(b["sets"][b["new"]]["x_P"] - b["sets"][b["ref"]]["x_P"]))
        b["Kb"], b["props"] = beam_stiffness(bolt_mat["E_b"], bolt_mat["nu_b"], b["r_b"], L)
        b["discrete"] = True
    return bolts


def _annulus_clipped(X, T, h, r_b, r_head, n_arc=256):
    """The nodes of the TRI6 faces T (exit facet) and their areas under the washer annulus r_b <= rho <= r_head of hole h, the faces
    not imprinted by the washer circle: each face's lumped nodal areas (constraints.lumped_areas) times the share of its area inside the
    annulus (shapely, both circles as n_arc-gons, in the plane normal to the axis). Returns (nodes, areas)."""
    from shapely.geometry import Point, Polygon
    from .constraints import lumped_areas
    from .mesh import hole_frame
    p0, u, _ = hole_frame(h)
    u = np.asarray(u, float) / np.linalg.norm(u)
    e1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    ann = Point(0.0, 0.0).buffer(float(r_head), n_arc // 4).difference(Point(0.0, 0.0).buffer(float(r_b), n_arc // 4))
    out = {}
    for t in np.asarray(T, int):
        Y = (X[t[:3]] - p0) @ np.column_stack([e1, e2])
        if np.linalg.norm(Y, axis=1).min() > r_head + 1e-9 and Polygon(Y).distance(Point(0.0, 0.0)) > r_head:
            continue
        tri = Polygon(Y)
        if tri.area <= 0:
            continue
        f = tri.intersection(ann).area / tri.area
        if f <= 1e-12:
            continue
        for n_, a_ in lumped_areas(X, t[None, :]).items():
            out[n_] = out.get(n_, 0.0) + f * a_
    nodes = np.array(sorted(out), int)
    return nodes, np.array([out[int(n_)] for n_ in nodes])


def shank_weights(b, x, d):
    """The weights of the twelve end dofs of a discrete shank (head: v_1, v_2, v_3, theta_1, theta_2, theta_3, then the nut) in
    its displacement along the global direction ``d`` at the height of the point ``x``: the cubic bending line of the beam
    (Hermite, xi = s / L from the head), v_1(s) = H1 v_1h + H2 theta_2h + H3 v_1n + H4 theta_2n and v_2(s) = H1 v_2h - H2 theta_1h
    + H3 v_2n - H4 theta_1n (beam_stiffness: dv_1/ds = theta_2, dv_2/ds = -theta_1), nothing along the axis (the wall rows act
    radially). Returns four vectors of three, the pseudo-nodes of the two fastening points."""
    from .constraints import _bolt_frame
    e1, e2, n = _bolt_frame(b["u"])
    xh = b["sets"][b["ref"]]["x_P"]; L = b["props"]["L"]
    xi = float(np.clip((np.asarray(x, float) - xh) @ n / L, 0.0, 1.0))
    H1, H2, H3, H4 = 1 - 3 * xi ** 2 + 2 * xi ** 3, L * (xi - 2 * xi ** 2 + xi ** 3), 3 * xi ** 2 - 2 * xi ** 3, L * (-xi ** 2 + xi ** 3)
    c1, c2 = float(np.asarray(d, float) @ e1), float(np.asarray(d, float) @ e2)
    head = np.array([c1 * H1, c2 * H1, 0.0, -c2 * H2, c1 * H2, 0.0])
    nut = np.array([c1 * H3, c2 * H3, 0.0, -c2 * H4, c1 * H4, 0.0])
    return np.stack([head[:3], head[3:], nut[:3], nut[3:]])


def contact_load(mesh, entry, beam_dof, n_total, kappa_A):
    """The load of a rigid beam that can only push (user, 19 Nov 2026: the HEB of the WB1.0 rig is not simulated, the load is
    the line of the beam on the web tops, but where the assembly sags more than the beam it stops pushing it down; the
    cylinders were displacement controlled). The beam is one extra node at ``beam_dof`` (its x, y fixed, its z the imposed
    displacement of the entry, ramped); every node P of the loaded facets is tied to it by a one-sided spring along z,
    overlap p = u_Pz - u_Bz (positive while the beam would enter the facet: it pushes with kappa A_P p), open when the
    facet has sagged below the beam (p < 0: no force, the load goes to the regions still in contact). No bed (user,
    19 Nov 2026: "ignore the mortar"): run_nl lowers the beam onto the assembly sagged under its weight and the pretension
    until it touches the highest node; the stiffness per area ``kappa_A`` of the steel on the concrete is the one of the
    interface elements (K_nn). Returns the
    nonlinear.Unilateral, the node of every row and its tributary area."""
    from . import nonlinear as nl
    from .constraints import lumped_areas
    X = np.asarray(mesh.nodes, float)
    area = {}
    for m, fi in entry["facets"]:
        for P, a in lumped_areas(X, np.asarray(mesh.facet_tris[(int(m), int(fi))])).items():
            area[P] = area.get(P, 0.0) + a
    P = np.array(sorted(area), dtype=np.int64); A = np.array([area[int(p)] for p in P])
    B = beam_dof // 3
    nodes = np.stack([P, np.full(len(P), B)], axis=1)
    v = np.zeros((len(P), 2, 3)); v[:, 0, 2] = 1.0; v[:, 1, 2] = -1.0
    beam = nl.Unilateral(n_total, nodes, v, kappa_A * A, kind=["load"] * len(P), area=A, ref=[("beam", int(p)) for p in P])
    return beam, P, A


def plate_groups(supports, tol=1.0):
    """The hinged supports by plate: the "plate" key of a support when it has one, else the support lines on one axis share a plate
    (the WB1.0 rig: one plate straddles the 60 mm gap between two boundary pieces, both strips on it turn together)."""
    out, axes = {}, []
    for s in supports:
        if "plate" in s:
            out.setdefault(f"plate {s['plate']}", []).append(s); continue
        p0, p1 = (np.asarray(v, float) for v in s["line"]); t = (p1 - p0) / np.linalg.norm(p1 - p0)
        for k, (q0, u) in enumerate(axes):
            off = lambda x: np.linalg.norm(np.cross(x - q0, u))               # noqa: E731
            if abs(abs(t @ u) - 1.0) < 1e-6 and off(p0) < tol and off(p1) < tol:
                out[f"axis {k}"].append(s); break
        else:
            axes.append((p0, t)); out[f"axis {len(axes) - 1}"] = [s]
    return out


def hinge_plates(mesh, by_index, plates, n_total, kappa_A):
    """The supports of the WB1.0 rig (user, 19 Nov 2026: "the support should be smooth when it is simply supported"): a bearing plate
    welded on a cylinder along the support line, so the plate turns about that line; "the real supports are plates normal to the
    surface, so the module is allowed to slide parallel to the plate"). A line support with "hinge": true is one rigid plate against
    its facet, one extra node per support (``plates[i]["dof"]``: its x slot is the rotation theta about the line, its y, z fixed):
    every node P of the support strip (the band of the line on its facet, constraints.support_basis) rests on the plate by a
    one-sided spring along the outward normal n of the facet, overlap p = u_P . n - theta n . (t x (P - p0)) (positive while the
    facet would enter the plate: it pushes P back along -n with kappa A_P p), open when the facet lifts off; nothing along the
    plate, the facet slides on it freely (frictionless). Before, every node of the 50 mm strip had u_z = 0: two rows of fixed nodes held the
    facet against turning, a clamping moment the rig has not, and the widest cracks of the run opened at the supports. Returns one
    nonlinear.Unilateral per plate (plate_groups: the lines on one axis share one plate)."""
    from . import nonlinear as nl
    from .constraints import lumped_areas, support_basis
    X = np.asarray(mesh.nodes, float)
    out = []
    for pl in plates:
        rows = []
        q0, q1 = (np.asarray(v, float) for v in pl["supports"][0]["line"])        # the axis of the plate: its first line
        t = (q1 - q0) / np.linalg.norm(q1 - q0)
        for s in pl["supports"]:
            _, P = support_basis(mesh, by_index, s)
            P = np.asarray(P, dtype=np.int64)
            tri_area = lumped_areas(X, np.asarray(mesh.facet_tris[(int(s["module"]), int(s["facet"]))]))
            A = np.array([tri_area.get(int(q), 0.0) for q in P])
            n = np.asarray(by_index[int(s["module"])]["normals"][int(s["facet"])], float); n = n / np.linalg.norm(n)     # outward: into the plate
            lever = np.cross(t, X[P] - q0) @ n                        # the plate's move along n at P per unit rotation about the axis
            v = np.zeros((len(P), 2, 3)); v[:, 0, :] = n; v[:, 1, 0] = -lever
            rows.append((np.stack([P, np.full(len(P), pl["dof"] // 3)], axis=1), v, A, [("support", int(s["module"]), int(q)) for q in P]))
        nodes, v, A = (np.concatenate([r[k] for r in rows]) for k in range(3))
        out.append(nl.Unilateral(n_total, nodes, v, kappa_A * A, kind=["support"] * len(A), area=A, ref=sum((r[3] for r in rows), [])))
    return out


def bolt_state(mesh, bolts, bolt_mat, springs, u, f):
    """The rows of fesolver.run.bolt_results for a state of a nonlinear run: N (tension positive), V and M of every shank
    from its beam, the stresses, and per plate the bearing and head pressures of the closed nodes; then the contact of the
    plates (closed and open nodes, largest pressure, opening and overlap)."""
    from .run import q_base
    rows, contact = [], {}
    bear = springs.get("bearing")
    if bear is not None:
        lam = bear.force(u); closed = bear.closed(u); ref = np.array(bear.ref)
    for b in bolts:
        qa, qb = q_base(mesh, b["index"], 0), q_base(mesh, b["index"], 1)
        r_end = b["Kb"] @ np.concatenate([u[qa:qa + 6], u[qb:qb + 6]]) - np.concatenate([f[qa:qa + 6], f[qb:qb + 6]])
        rA, rB = r_end[:6], r_end[6:]
        N, V, M = float(rB[2]), float(np.hypot(rA[0], rA[1])), float(max(np.hypot(rA[3], rA[4]), np.hypot(rB[3], rB[4])))
        pr = b["props"]
        s_N, s_M, tau = N / pr["A"], M / pr["W"], V / pr["A"]
        s_vm = float(np.sqrt((abs(s_N) + s_M) ** 2 + 3 * tau ** 2))
        plates = {}
        for m in (b["ref"], b["new"]):
            pl = dict(p_bear_max=0.0, p_bear_mean=float(V / (2 * b["r_b"] * b["sets"][m]["t"])), wall_active=0, wall_released=0, p_head_max=0.0,
                      p_head_mean=float(max(N, 0.0) / (np.pi * (b["r_head"] ** 2 - b["r_b"] ** 2))), head_active=0, head_released=0, t=float(b["sets"][m]["t"]))
            if bear is not None:
                k = (ref[:, 0] == b["index"]) & (ref[:, 1] == m)
                for kind, key in (("wall", "bear"), ("head", "head")):
                    kk = k & (bear.kind == kind); act = kk & closed & (lam > 0)
                    pl[f"p_{key}_max"] = float((lam[act] / np.maximum(bear.area[act], 1e-30)).max()) if act.any() else 0.0
                    pl[f"{kind}_active"] = int(act.sum()); pl[f"{kind}_released"] = int(kk.sum() - act.sum())
            plates[str(m)] = pl
        out_b = dict(index=b["index"], ref=b["ref"], new=b["new"], N=N, V=V, M=M, sigma_N=float(s_N), sigma_M=float(s_M), tau=float(tau),
                     sigma_vM=s_vm, factor=float(bolt_mat["f_yb"] / s_vm) if s_vm > 0 else float("inf"), plates=plates)
        rows.append(out_b)
    con = springs.get("contact")
    if con is not None:
        ov = con.overlap(u); lam = con.force(u); act = lam > 0
        pairs = {}
        for pair in dict.fromkeys(con.ref):
            k = np.array([r == pair for r in con.ref])
            pairs[",".join(map(str, pair))] = dict(closed=int((k & act).sum()), open=int((k & ~act).sum()),
                                                   p_max=float((lam[k & act] / np.maximum(con.area[k & act], 1e-30)).max()) if (k & act).any() else 0.0)
        contact = dict(closed=int(act.sum()), open=int((~act).sum()), p_max=float((lam[act] / np.maximum(con.area[act], 1e-30)).max()) if act.any() else 0.0,
                       gap_max=float(max(ov.max(), 0.0)), opening_max=float(max(-ov.min(), 0.0)), pairs=pairs)
    return rows, contact


class SkinLaw:
    """The smooth fields of the skin (user, 19 Nov 2026: "why are the stresses so spurious? you need to smooth it"), as the coupon pages
    make them (fesolver.recovery): the strain of every skin node is the linear fit over the patch of the integration points around it
    (Zienkiewicz and Zhu), the stress is the material law at the node, driven by that strain through the steps with a history of its own
    at the band of the node. The mean of the elements at a node, before, mixed with one element through the 15 mm plate the bending
    stress of points at a quarter and at three quarters of the depth, a pattern of patches over the elements."""

    def __init__(self, law, X, tets, idx, Lt, element=None, ngp=4):
        from . import microplane as mpl
        from . import recovery as rc
        from .cementitious2 import Cementitious2
        T = len(tets)
        if element in ("HEX20", "HEX27"):                       # the swept mesh: the points of its rule, corners/mid-edges(/face-centres)
            self.P = rc.patch_matrix(X, tets, rc.gp_xyz(X, tets, ngp, element=element), element=element).tocsr()[idx]
        else:
            self.P = rc.patch_matrix(X, tets, rc.gp_xyz(X, tets, 4)).tocsr()[idx]
        to_skin = (lambda v: rc.element_to_nodes(tets, v, len(X))[idx])          # noqa: E731
        self.h = to_skin(Lt)
        pts = rc.LawPoints.__new__(rc.LawPoints)
        pts.h, pts.n, pts.ft, pts.eps = self.h, len(idx), None, None
        pts.free, pts.ez = np.zeros(len(idx), bool), np.zeros(len(idx))
        if isinstance(law, Cementitious2):
            pts.law, pts.mat = "Cementitious2", law
            pts.kt, pts.kc = np.zeros((pts.n, 3)), np.zeros((pts.n, 3))
            pts.frame = np.broadcast_to(np.eye(3), (pts.n, 3, 3)).copy(); pts.has = np.zeros(pts.n, bool)
        else:                                                     # M7: its constants per element (fitted at the bands) as the mean at the node
            args = {k: getattr(law, k) for k in ("E", "nu", "fc", "k1", "c17", "h0")}
            args = {k: (to_skin(np.asarray(v, float)) if np.ndim(v) and np.size(v) == T else v) for k, v in args.items()}
            pts.law, pts.mat, pts.state = "M7", mpl.M7(**args), mpl.new_state_m7(pts.n)
        self.pts = pts

    def step(self, eps_gp):
        """The strains (n, 6) and the stresses (n, 6) of the skin nodes for the strains of the integration points (T, g, 6) of a step."""
        sig = self.pts.step(self.P @ np.asarray(eps_gp, float).reshape(-1, 6))
        return self.pts.eps, sig


def _skin_average(tets, index, n_nodes):
    """Sparse matrix from element values to the mean over the elements at each skin node."""
    new = -np.ones(n_nodes, int); new[index] = np.arange(len(index))
    t = np.repeat(np.arange(len(tets)), tets.shape[1]); n = new[tets.ravel()]
    k = n >= 0
    A = sp.coo_matrix((np.ones(k.sum()), (n[k], t[k])), shape=(len(index), len(tets))).tocsr()
    return sp.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)) @ A


def piece_table(bars, step=10.0):
    """The roving pieces as nonlinear.Reinforcement cuts them (every segment into ceil(L / step) pieces): their midpoints (P, 3) and
    whether they are weft."""
    mid, weft = [], []
    for p0, p1, area, kind in bars:
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); d = p1 - p0; L = np.linalg.norm(d)
        if L < 1e-9:
            continue
        npc = max(1, int(np.ceil(L / step)))
        mid += [p0 + d * (k + 0.5) / npc for k in range(npc)]; weft += [kind == "weft"] * npc
    return dict(mid=np.asarray(mid, float).reshape(-1, 3), weft=np.asarray(weft, bool))


def gauss_volumes(X, tets, element=None, ngp=4):
    """The volume of every integration point (T, g): V / 4 of a TET10 (its four-point rule, equal weights), det J_g w_g of a Hex20."""
    from . import elements as el
    if element in ("HEX20", "HEX27"):
        if element == "HEX27":
            from . import hex27 as hx
        else:
            from . import hex20 as hx
        from .nonlinear import hex_rule
        _, w, dN = hx._rule(hex_rule(ngp))
        return np.linalg.det(hx.jacobians(np.asarray(X, float), np.asarray(tets), dN)) * w[None, :]
    _, _, V = el.jacobians(np.asarray(X, float), np.asarray(tets))
    return np.repeat(np.abs(V)[:, None] / 4.0, 4, axis=1)


def bands_of(spec):
    """The mean band and the knots of the mesh of a case."""
    import module_calibration as mc
    from .geometry import apply_lines, assembly_solids, bolt_records, build_module, resolve_instructions, touching_facets
    from .mesh import mesh_assembly
    from .run import load_case
    case = load_case(spec); material = dict(case.get("material") or {})
    mod = build_module({**(case.get("parameters") or {}), **{k: material[k] for k in ("l_x", "l_y", "n_layers") if k in material}})
    kind, instructions = case.get("kind", "TMSE"), resolve_instructions(case.get("assembly", case.get("instructions", "unit")))
    solids = apply_lines(__import__("fesolver.real_assembly", fromlist=["case_solids"]).case_solids(case, mod, kind, instructions)[0], case)
    if not case.get("real"):
        bolt_records(mod, kind, instructions, solids, touching_facets(solids))    # the holes of a bolted kind, as the run meshes them
    from .run import mesh_case
    mesh = mesh_case(dict(case, element="TET10"), solids, float(case.get("mesh_size", mod.h)))     # the bands of the TET10 mesh
    X, tets = np.asarray(mesh.nodes, float), np.asarray(mesh.tets)
    return dict(band=mc.mesh_band(X, tets), knots=mc.knots(X, tets), tets=len(tets), nodes=len(X))


def run_nl(spec, out_dir, progress=None, verbose=True):
    """Geometry, mesh, ties, law, rovings and the incremental solution of one case; returns the name of the run."""
    from . import elements as el
    from . import nonlinear as nl
    from .geometry import apply_lines, assembly_solids, bolt_records, bolts_json, build_module, resolve_instructions, touching_facets
    from .mesh import mesh_assembly
    from .constraints import node_constraint_force
    from .material import bolt_material
    from .run import (_with_points, assemble_and_factor, bolt_stiffness, case_element, check_swept_case, element_name, load_case, load_vector, mesh_case,
                      mesh_stiffness, n_total_dofs, prepare_bolts, q_base, skin_of, skin_of_any, step_wall_rows)

    case = load_case(spec)
    if case.get("parametric"):                                    # a design p on the base topology (user, 29 Nov 2026: "use it"):
        from . import param_run                                   # the mesh X(p) and the frozen rovings, fesolver/param_run.py
        if not param_run.ACTIVE[0]:
            return param_run.run_param(case, out_dir, progress=progress, verbose=verbose)
    an = dict(case["analysis"])
    # the element (run.case_element; 27 Nov 2026: one mesher, the swept one, Gmsh removed): TET10 (the default, the swept Hex20 columns
    # cut into tetrahedra), Hex20R (2 x 2 x 2) or Hex27; every body meshed on its own, interfaces node to surface
    hex_el = case_element(case)
    mesher = "swept27" if hex_el == "HEX27" else "swept"
    hexmesh = hex_el in ("HEX20", "HEX27")
    own_mesh = True                                                # every body meshed on its own: interfaces node to surface
    if hexmesh and str(an.get("geometry", "linear")) == "nonlinear":
        raise nl_mod().Hex20NotSupported("mesher 'swept' (Hex20): the geometric nonlinearity (geometry 'nonlinear', Total Lagrangian) is implemented "
                                         "for the TET10 solid only; run the Hex20 case geometrically linear or with the element TET10")
    log = print if verbose else (lambda *a, **k: None)
    name = case.get("name", "case"); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _marks = [("start", t0)]

    def setup_mark(part):
        _marks.append((part, time.time()))
    status_path = out / f"{name}_status.json"

    def tick(pct, msg, **kw):
        status_path.write_text(json.dumps(dict(percent=float(pct), stage=msg, elapsed=time.time() - t0, **kw)))
        if progress:
            progress(pct, msg)
        log(f"[{hms(time.time() - t0)}] {pct:5.1f} % {msg}", flush=True) if verbose else None

    tick(1, "building the geometry")
    kind = case.get("kind", "TMSE")
    material = dict(case.get("material") or {})
    mod = build_module({**(case.get("parameters") or {}), **{k: material[k] for k in ("l_x", "l_y", "n_layers") if k in material}})
    instructions = resolve_instructions(case.get("assembly", case.get("instructions", "unit")))
    solids = apply_lines(__import__("fesolver.real_assembly", fromlist=["case_solids"]).case_solids(case, mod, kind, instructions)[0], case)
    by_index = {s["index"]: s for s in solids}
    pairs = touching_facets(solids)
    if case.get("real"):                                          # the tested stacking (fesolver.real_assembly): bolts at the measured holes when in contact
        from .real_assembly import case_bolts, ties as real_ties
        bolts = case_bolts(case, solids)                          # builder "package" (the WB2.0 runs, 27 Nov 2026): the package's bolts
    else:
        bolts = bolt_records(mod, kind, instructions, solids, pairs)
    tie = case.get("tie") or ("contact" if bolts else "nts")
    if case.get("real") and tie == "contact" and case["real"].get("builder") != "package":   # builder "package": every touching pair in contact
        tie = real_ties(solids, pairs)
    bearing = case.get("bearing", "unilateral")
    bolt_cfg = bolt_config(case, bolts, solids)                    # the model of the bolts (discrete / beam), d_b, d_head; the holes and head circles set
    if bolt_cfg["model"] == "discrete":
        bearing = "unilateral"                                    # the interfaces of the shank and the head: one-sided by definition
    if tie == "contact" and not bolts:
        if pairs:
            raise ValueError(f"the contact interface needs bolts: kind {kind} has none, use a bonded tie (nts, mortar) or the kind TMSEB or TMSB")
        tie = "nts"                                               # a single module: no interface, the tie has nothing to act on
    bolt_mat = bolt_material(material)
    setup_mark("geometry")                                         # the setup in parts (26 Nov 2026): where its time goes
    l_e = float(case.get("mesh_size", mod.h))
    if hexmesh:
        check_swept_case(case, kind, bolts, tie, pairs, nonlinear=True)                # the mortar tie: a named refusal (run.py)
    mesh = mesh_case(case, solids, l_e, tick=lambda msg: tick(3, msg))
    element, ngp = (hex_el, mesh.n_gauss ** 3) if hexmesh else (None, 4)
    el_name = element_name(mesh)                                  # "TET10" or "Hex20R (2x2x2)"
    mesh_text = (f"swept {el_name}, {mesh.n_layers} layers" + (", web conforming" if mesh.conforming else "")
                 + (f", columns {mesh.sweep}" if mesh.sweep != "vertical" else ""))
    mesh.spec_cache = {}
    prepare_bolts(mesh, bolts, bolt_mat)
    if bolt_cfg["model"] == "discrete":
        discrete_shanks(bolts, bolt_mat, mesh)                          # the shank from the head to the nut, its ends on the outer faces
    X, tets = np.asarray(mesh.nodes, float), np.asarray(mesh.hexes if hexmesh else mesh.tets)
    n3, n_all = 3 * len(X), n_total_dofs(mesh, bolts)
    setup_mark("mesh")
    law, eps_c1 = laws_of(an, X, tets, tick, element=element) if hexmesh else laws_of(an, X, tets, tick)
    setup_mark("law constants")
    imperf = an.get("imperfection")
    if imperf:                                                      # the tensile strength scattered over the module (25 Nov 2026)
        law, imperf_info = imperfect(law, X, tets, imperf)
        log("imperfection: tensile strength x (1 + %g g), g a smooth Gaussian field, correlation length %g mm, seed %d: factor %.3f to %.3f, "
            "mean %.4f" % (imperf_info["cov"], imperf_info["length"], imperf_info["seed"], imperf_info["min"], imperf_info["max"], imperf_info["mean"]),
            flush=True)
    loads = case.get("loads", [])
    disp = [e for e in loads if e["type"] == "displacement"]
    if len(disp) > 1:
        raise ValueError("the nonlinear analysis takes one imposed displacement (it is the control of the run)")
    force = [e for e in loads if e["type"] not in ("displacement", "self_weight", "pretension")]
    F_p = sum(float(e["F_p"]) for e in loads if e["type"] == "pretension")
    if F_p and not bolts:
        raise ValueError("a pretension entry needs bolts (kind TMSEB or TMSB)")
    if not disp and not force:
        raise ValueError("the case has no load to ramp: add an imposed displacement or a force load")
    push = bool(disp and disp[0].get("unilateral"))                 # the beam that can only push (contact_load): no node is prescribed
    pres = dict(disp[0], scale="none") if disp and not push else None
    rho = float(material.get("rho_c", material.get("rho", 2.4e-6)))
    tick(8, f"constraints: supports and {len(pairs)} {'contact' if tie == 'contact' else 'contact and bonded' if isinstance(tie, dict) else 'bonded'} interfaces" + (f", {len(bolts)} bolts" if bolts else ""))
    sysm = assemble_and_factor(mesh, by_index, pairs, case.get("supports", []), dict(E=float(an["E"]), nu=float(an["nu"])), lambda *a, **k: None, t0,
                               tie, None, case.get("solver", "auto"), E=float(an["E"]), prescribed=pres, bolts=bolts, bearing=bearing, penalty=True, factor=False, hinge_rows=True)
    T, g = sysm["T"], np.asarray(sysm["g"], float)
    setup_mark("constraints")
    n_mesh = n_all                                                # the dofs of the mesh and the bolts; the beam node after them
    beam = None
    if push:
        nb = n_all; n_all += 3
        T = sp.vstack([T.tocsr(), sp.csr_matrix((3, T.shape[1]))]).tocsr()          # the beam node is prescribed: x, y 0, z the imposed w
        g = np.concatenate([g, [0.0, 0.0, float(np.asarray(disp[0]["u"], float)[2])]])
    plates = []                                                   # the hinged supports: one node per plate, its x slot the free rotation
    for key, sups in plate_groups([q for q in case.get("supports", []) if q.get("hinge")]).items():
        plates.append(dict(dof=n_all, supports=sups, key=key)); n_all += 3
        T = sp.hstack([sp.vstack([T.tocsr(), sp.csr_matrix((3, T.shape[1]))]), sp.csr_matrix(([1.0], ([n_all - 3], [0])), shape=(n_all, 1))]).tocsr()
        g = np.concatenate([g, np.zeros(3)])
    K_c = float(an.get("K_nn", float(an.get("penalty", 10.0)) * float(an["E"]) / float(mod.h)))      # MPa/mm: the interface, the beam, the plates
    plate_springs = hinge_plates(mesh, by_index, plates, n_all, K_c) if plates else []
    # the rotation of every plate: 1 N mm/rad (no plate is free when all its rows open), or the rotational spring "k_theta" [N mm/rad]
    # of its supports (27 Nov 2026, the equivalent boundary of a cell cut out of an assembly: the rest of the assembly holds the cut
    # against turning with k_theta = 4 E I / (L + l), the slope of a beam of span L under its central load at the cell boundary)
    # Not an equivalent of the assembly (27 Nov 2026, outputs/pu_study/scale_report.py): there the cell boundary carries the sagging
    # moment V (L - l) / 2 fixed by equilibrium, a spring against turning only adds a hogging one. The key stays for other uses.
    k_theta = [max(1.0, float(next((s["k_theta"] for s in q["supports"] if s.get("k_theta") is not None), 1.0))) for q in plates]
    K_th = sp.csr_matrix((np.asarray(k_theta, float), ([q["dof"] for q in plates], [q["dof"] for q in plates])), shape=(n_all, n_all)) if plates else None   # 1 N mm/rad: no plate is free when all its rows open
    if plates:
        which = ", ".join("%s: %d line(s)" % (q["key"], len(q["supports"])) for q in plates)
        log(f"[{hms(time.time() - t0)}] {sum(len(q['supports']) for q in plates)} hinged support lines on {len(plates)} plate(s) ({which}), "
            f"each a rigid plate on a cylinder along its line, "
            f"{sum(q.n_rows for q in plate_springs)} strip nodes resting on the plates (one-sided along the facet normal, sliding along the plate free, "
            f"K_nn {K_c:.0f} MPa/mm), " + ("the plates turn freely" if max(k_theta) <= 1.0 else
                                           "rotational springs k_theta " + ", ".join(f"{k:.4g}" for k in k_theta) + " N mm/rad"), flush=True)
    pad = (lambda v: v if v is None or len(v) == n_all else np.concatenate([v, np.zeros(n_all - len(v))]))
    w_imp = float(np.abs(g).max())
    fext = np.zeros(n_all)
    for e in force:
        fext += pad(load_vector(e, mesh, by_index, rho, bolts))
    f0 = pad(load_vector(dict(type="self_weight"), mesh, by_index, rho, bolts)) if case.get("self_weight", True) else None
    if push:
        K_load = K_c
        beam, load_nodes, load_area = contact_load(mesh, disp[0], nb, n_all, K_load)
        log(f"[{hms(time.time() - t0)}] load by a rigid beam that only pushes: {len(load_nodes)} nodes of {len(disp[0]['facets'])} facets "
            f"({load_area.sum():.0f} mm2) on one-sided springs along z, K_nn {K_load:.0f} MPa/mm; a node that sags below the beam carries no load", flush=True)
    F_ext = float(np.abs(fext[2:n3:3].sum()))
    extra, springs, penalty, F_0 = None, {}, float(an.get("penalty", 10.0)), 0.0
    prox_info = None
    if bolts:
        prox = None
        hex_iface = False                                         # set below with the proximity contact; "proximity": false needs it too
        if an.get("proximity", True) and (tie == "contact" or isinstance(tie, dict)):      # every two bodies not bonded: no body enters another
            from .constraints import interface_contact, proximity_contact
            search = float(an.get("contact_search", 0.5 * l_e))
            prox = None
            K_nn = float(an.get("K_nn", penalty * float(an["E"]) / float(mod.h)))      # MPa/mm: the normal stiffness of the interface
            hex_iface = False
            if an.get("contact") == "interface" and own_mesh:     # Hex20: the bodies are meshed on their own, the interface is node to surface on the touching facets
                hex_iface = True
                prox = dict(nodes=np.zeros((0, 7), int), v=np.zeros((0, 7, 3)), g0=np.zeros(0), area=np.zeros(0), ref=[], n_overlap=0, overlap_max=0.0)
                n_rows = sum(len(q["nodes"]) for q in sysm["contact_info"].values())
                log(f"[{hms(time.time() - t0)}] interface elements on the swept Hex20 mesh: {n_rows} slave nodes of the touching facets on the faces of the "
                    f"other body (node to surface, one pass), K_nn {K_nn:.0f} MPa/mm, K_tt 0 (frictionless), no tension; no proximity search", flush=True)
            elif an.get("contact") == "interface":                # interface elements only (ATENA's, K_tt = 0): no penalty contact on the facets, no search
                prox = interface_contact(mesh, by_index, bonded_bodies(tie, pairs), skip=set())
                if prox is None:
                    log(f"[{hms(time.time() - t0)}] interface contact: no coincident nodes (the mesh is not conforming), proximity contact instead", flush=True)
                else:
                    log(f"[{hms(time.time() - t0)}] interface elements: {len(prox['nodes'])} node pairs of the conforming mesh, K_nn {K_nn:.0f} MPa/mm, "
                        f"K_tt 0 (frictionless), no tension, no cohesion; no penalty contact, no proximity search", flush=True)
            if prox is None:
                prox = proximity_contact(mesh, by_index, bonded_bodies(tie, pairs), search, skip=contact_skip(sysm))
            prox_info = dict(rows=int(len(prox["nodes"])), search=search, overlap_nodes=int(prox["n_overlap"]), overlap_max=round(float(prox["overlap_max"]), 3),
                             pairs=sorted({f"{a}-{b}" for a, _, b, _ in prox["ref"]}))
            if not prox.get("interface"):
              log(f"[{hms(time.time() - t0)}] proximity contact: {prox_info['rows']} node rows within {search:g} mm, both passes; "
                f"{prox_info['overlap_nodes']} nodes start inside another body (largest {prox_info['overlap_max']:.2f} mm), closed strain-free", flush=True)
        iface = an.get("contact") == "interface" and prox is not None and prox.get("interface", False)
        disc = bolt_cfg["model"] == "discrete"
        springs = springs_of(sysm, tie, bearing, penalty * float(an["E"]) / float(mod.h), n_all, prox=prox,
                             facet_contact=not iface, kappa_contact=K_nn if (iface or hex_iface) else None,
                             discrete={b["index"]: b for b in bolts} if disc else None, kappa_bear=K_c if disc else None)
        if getattr(mesh, "joint", None) is not None and springs.get("contact") is not None:
            # "joint": "matched" (fesolver/joint_matched.py, 28 Nov 2026): the matched node pairs and the wall rows by the augmented
            # Lagrangian in place of the node-to-surface rows with K_nn
            from .joint_matched import contact_of
            if mesh.joint.get("kind") == "conforming" and an.get("interface_law", "frictionless") != "rigid":
                # "joint": "conforming" with "interface_law" "frictionless" / "mohr_coulomb" (fesolver/interface3d.py, user 29 Nov 2026:
                # "this is a 3d interface layer"): the zero-thickness interface element on the paired Quad9 faces, "frictionless" by
                # default (user, 29 Nov 2026: "drop the AL"); "rigid" keeps the augmented Lagrangian of the pairs (dropped, not used)
                from .interface3d import members_of
                springs["contact"], springs["contact_shear"] = members_of(mesh, sysm, n_all, an, K_c, log=lambda m: log(f"[{hms(time.time() - t0)}] {m}", flush=True))
            else:
                springs["contact"] = contact_of(mesh, sysm, n_all, an, l_e=float(mesh.profile.get("l_e", l_e)), log=lambda m: log(f"[{hms(time.time() - t0)}] {m}", flush=True))
        if disc:
            nw = int((springs["bearing"].kind == "wall").sum()) if springs["bearing"] is not None else 0
            log(f"[{hms(time.time() - t0)}] discrete bolts: {len(bolts)} linear-elastic Timoshenko shanks from the head to the nut "
                f"(d_b {bolt_cfg['d_b']:g} mm = the hole, grip {np.mean([b['props']['L'] for b in bolts]):.1f} mm), "
                f"{nw} hole-wall and {springs['bearing'].n_rows - nw if springs['bearing'] is not None else 0} head/nut interface rows "
                f"(d_head {bolt_cfg['d_head']:g} mm, imprinted in the mesh), one-sided, frictionless, K_nn {K_c:.0f} MPa/mm", flush=True)
        Kx = bolt_stiffness(mesh, bolts).tocsr()
        if Kx.shape[0] < n_all:
            Kx = sp.block_diag([Kx, sp.csr_matrix((n_all - Kx.shape[0], n_all - Kx.shape[0]))]).tocsr()
        if K_th is not None:
            Kx = (Kx + K_th).tocsr()
        extra = dict(n=n_all - n3, K=Kx, springs=[q for q in springs.values() if q is not None] + plate_springs)
        if F_p:                                               # the initial force of the shanks: the plates compress under the heads, a shank keeps a part of it
            tick(8.5, "pretension: the initial force of the shanks on the elastic state")
            K0 = (sp.block_diag([mesh_stiffness(mesh, float(an["E"]), float(an["nu"])), sp.csr_matrix((n_all - n3, n_all - n3))]) + Kx).tocsr()
            # "joint": "conforming" (user, 29 Nov 2026: "i want conforming mesh all across the symmetric waterbomb"; review I1): the
            # calibration with the joint by its own law (pretension_joint "own", interface3d.elastic_with_joint), the rest as before;
            # every other joint, or "elastic": all springs by their elastic tangents as before
            own = (getattr(mesh, "joint", None) or {}).get("kind") == "conforming" and an.get("pretension_joint", "own") == "own"
            from .interface3d import elastic_with_joint, joint_members
            jm = joint_members(extra["springs"]) if own else []
            own = own and bool(jm)                                # the interface layer only (the AL is dropped: as before)
            for q in extra["springs"]:
                if not any(q is j for j in jm):
                    K0 = K0 + q.tangent(np.zeros(n_all), elastic=True)
            f_pre = pad(load_vector(dict(type="pretension", F_p=F_p, F_0=F_p), mesh, by_index, rho, bolts))
            if own:
                u_pre, _ = elastic_with_joint(K0, T, f_pre, jm, log=lambda m: log(f"[{hms(time.time() - t0)}] pretension: {m}", flush=True))
            else:
                u_pre = T @ nl._factor((T.T @ K0 @ T).tocsc()).solve(T.T @ f_pre)
            N1 = float(np.mean([b["N"] for b in bolt_state(mesh, bolts, bolt_mat, {}, u_pre, f_pre)[0]]))
            F_0 = F_p ** 2 / N1 if N1 > 0 else F_p
            f_pre = pad(load_vector(dict(type="pretension", F_p=F_p, F_0=F_0), mesh, by_index, rho, bolts))
            if own:                                               # the check: the shank force at F_0 (the joint law is one-sided)
                u_chk, _ = elastic_with_joint(K0, T, f_pre, jm)
                N_chk = float(np.mean([b["N"] for b in bolt_state(mesh, bolts, bolt_mat, {}, u_chk, f_pre)[0]]))
                log(f"[{hms(time.time() - t0)}] pretension: at F_0 the shanks carry {N_chk / 1e3:.4g} kN (F_p {F_p / 1e3:.3g} kN)", flush=True)
                del u_chk
            f0 = f_pre if f0 is None else f0 + f_pre
            log(f"[{hms(time.time() - t0)}] pretension: F_p = {F_p / 1e3:.3g} kN per shank needs the initial force F_0 = {F_0 / 1e3:.3g} kN", flush=True)
            del K0
    if plate_springs and extra is None:                           # an assembly without bolts on hinged supports
        extra = dict(n=n_all - n3, K=K_th, springs=list(plate_springs))
    if beam is not None:                                          # the beam rows join the other one-sided springs
        if f0 is not None:                                        # the beam is lowered onto the assembly as it hangs under its weight and the pretension (no bed,
            tick(8.7, "the beam: the elastic state under the self-weight and the pretension, the beam lowered onto it")    # user 19 Nov 2026: "ignore the mortar")
            K0 = sp.block_diag([mesh_stiffness(mesh, float(an["E"]), float(an["nu"])), sp.csr_matrix((n_all - n3, n_all - n3))]).tocsr()
            own = (getattr(mesh, "joint", None) or {}).get("kind") == "conforming" and an.get("pretension_joint", "own") == "own"
            jm = []
            if extra is not None:
                from .interface3d import elastic_with_joint, joint_members
                jm = joint_members(extra["springs"]) if own else []      # the joint by its own law, as the pretension (29 Nov 2026)
                K0 = K0 + (extra["K"] if extra.get("K") is not None else 0)
                for q in extra["springs"]:
                    if not any(q is j for j in jm):
                        K0 = K0 + q.tangent(np.zeros(n_all), elastic=True)
            if jm:
                u_sw, _ = elastic_with_joint(K0, T, f0, jm)
            else:
                u_sw = T @ nl._factor((T.T @ K0 @ T).tocsc()).solve(T.T @ f0)
            sag = u_sw[3 * load_nodes + 2]
            beam.g0 = np.full(len(load_nodes), float(sag.max()))  # straight and rigid, it first touches the highest facet node; the others start with the gap sag_max - sag
            log(f"[{hms(time.time() - t0)}] the beam is lowered onto the sagged facets: sag {-sag.max():.3f} to {-sag.min():.3f} mm under the self-weight{' and the pretension' if F_p else ''}, "
                f"it touches the highest node first, the others start up to {sag.max() - sag.min():.3f} mm below it", flush=True)
            del K0
        extra = extra or dict(n=n_all - n3, K=None, springs=[])
        extra["springs"] = list(extra["springs"]) + [beam]
    if float(an.get("K_min_ratio", 0.0)) > 0.0 and extra is not None:
        # (user, 29 Nov 2026: "you need to regularize, like in atena"): the open rows keep K_min_ratio x their stiffness
        n_m = nl.set_min_stiffness(extra["springs"], an["K_min_ratio"])
        log(f"[{hms(time.time() - t0)}] open contact and interface rows keep {float(an['K_min_ratio']):g} x their normal stiffness "
            f"(ATENA's K_nn,min), {n_m} members", flush=True)
    setup_mark("bolts, contact, loads")
    schedule = load_schedule(an)                                   # the load steps and their substeps (the Solver tab), or n_steps equal steps
    n_steps = len(schedule) if schedule is not None else int(an.get("n_steps", 30))
    sv = solver_options(an)
    geometry = str(an.get("geometry", "linear"))
    if geometry not in ("linear", "nonlinear"):
        raise ValueError(f"analysis.geometry is 'linear' or 'nonlinear', not {geometry!r}")
    gnl = geometry == "nonlinear"
    if gnl:
        log(f"[{hms(time.time() - t0)}] geometric nonlinearity: Total Lagrangian (Green-Lagrange strain, second Piola-Kirchhoff stress), "
            f"rovings along their current chords, interface rows " + ("along the current normals" if an.get("follow_contact") else "along the undeformed normals"), flush=True)
    f_ru = float(an["f_ru"]) if an.get("rupture", True) else 1e6
    E_r = float(an["E_r"])
    tick(9, "embedding the rovings")
    bars = case_bars(case) or roving_bars(solids, an)
    # the roving pieces: "step" (pieces of at most an["piece"] mm, their ends in whatever element holds them, the TET10 runs and the
    # Hex20 runs before 21 Nov 2026) or "host" (cut at the faces of the mesh, both ends of a piece in one element: the default on the
    # swept Hex20 mesh since 21 Nov 2026, the factor keeps the pattern of the elements, fesolver/hex_embed.py)
    piece_mode = str(an.get("roving_pieces", "host" if hexmesh else "step"))
    reinf = nl.Reinforcement(X, tets, bars, E_r=E_r, f_y=f_ru, eps_y=f_ru / E_r, step=float(an.get("piece", 10.0)), element=element, pieces=piece_mode,
                            implicit_rupture=sv["implicit_rupture"], rupture_w=float(an.get("rupture_w", 0.0)),
                            # analysis.bond "perfect" (as before) or "slip" with analysis.bond_law (nonlinear.BondLaw) (user, 28 Nov 2026: "roving bond-slip")
                            **({"bond": "slip", "bond_law": an.get("bond_law")} if an.get("bond", "perfect") == "slip" else {}),
                            # analysis.roving_outside "tie" (as before) or "drop": the pieces with an end outside the solid left out (28 Nov 2026)
                            **({"outside": "drop"} if an.get("roving_outside", "tie") == "drop" else {}),
                            # analysis.roving_compression "soft" (as before) or "elastic": the matrix of a slack piece (28 Nov 2026)
                            **({"compression": "elastic"} if an.get("roving_compression", "soft") == "elastic" else {}))
    if getattr(reinf, "bond", "perfect") == "slip":                # no slip on a symmetry plane: the roving goes on beyond it (28 Nov 2026)
        held = {ax: reinf.fix_slip("xyz".index(ax), float(v)) for ax, v in (case.get("symmetry") or {}).items() if ax in ("x", "y", "z")}
        log(f"[{hms(time.time() - t0)}] bond-slip: {reinf.n_slip} roving nodes, " + ", ".join(f"{n} held on the symmetry plane {ax}" for ax, n in held.items()), flush=True)
    host_info = getattr(reinf, "host_info", None)                  # Hex20: how every piece end found its host (inverse isoparametric map)
    if host_info is not None and host_info.get("pieces_mode") == "host":
        log(f"[{hms(time.time() - t0)}] rovings in Hex20 hosts, cut at the faces of the mesh: {host_info['pieces']} pieces in {host_info['chords']} chords "
            f"(mean {host_info['piece_mean']:.1f} mm), both ends of every piece in one element; {host_info['chords_left_out']} chords under "
            f"{0.05 * float(an.get('piece', 10.0)):.2f} mm left out ({100 * host_info['length_left_out_share']:.2f} % of the roving length); "
            f"{host_info['n_tie_err_over_1um']} piece ends outside the solid tied at the nearest face, up to {host_info['tie_err_max']:.1f} mm away", flush=True)
    elif host_info is not None:
        log(f"[{hms(time.time() - t0)}] rovings in Hex20 hosts: {host_info['inside']} of {host_info['points']} piece ends inside an element "
            f"(tie error {host_info['inside_dist_max']:.1e} mm); {host_info['clipped']} lie outside the solid (the package's roving grid at the ridges; "
            f"the TET10 embedding meets the same points) and are tied to the nearest element at its face, up to {host_info['clipped_dist_max']:.1f} mm away", flush=True)
    skin = skin_of_any(mesh, by_index) if own_mesh else skin_of(mesh, by_index)
    idx = skin["index"]
    Lt = nl.element_bands(X, tets, element)
    skin_law = None if an.get("light") else SkinLaw(law, X, tets, idx, Lt, element=element, ngp=ngp)
    f_t, E = float(an["f_t"]), float(an["E"])
    steps = dict(u=[], sigma_1=[], sigma_2=[], sigma_3=[], sigma_vM=[], eps_1=[], eps_2=[], eps_3=[], w_cr=[], eta_c=[])
    curve = dict(lam=[], w=[], w_max=[], F=[], iters=[], resid=[], broken=[], eps_r=[], eps_c=[], seconds=[])
    joints = dict(bolts=[], contact=[])                       # per step: the rows of the shanks and the state of the contact
    light = bool(an.get("light"))
    log_lines = []
    meta = dict(name=name, kind=kind, case=case, analysis=an, n_steps=n_steps, w_imposed=w_imp, F_ext=F_ext, eps_c1=eps_c1, tie=tie,
                bolts=bolts_json(bolts), bolt=dict(bolt_mat, d_b=2 * bolts[0]["r_b"], d_head=2 * bolts[0]["r_head"], model=bolt_cfg["model"], n=len(bolts), F_p=F_p, F_0=F_0,
                                                   penalty=penalty, bearing=bearing) if bolts else None,
                nodes=len(X), tets=len(tets), dofs=n_all, retained=T.shape[1], pieces=int(reinf.n_pieces), rovings=len(bars), pairs=[list(map(int, p)) for p in pairs],
                bands=[float(Lt.min()), float(Lt.mean()), float(Lt.max())], l_e=l_e, modules=[dict(index=int(q["index"]), type=q["type"]) for q in solids],
                supports=[_with_points(e, by_index, support=True) for e in case.get("supports", [])], loads=[_with_points(e, by_index) for e in loads],
                proximity=prox_info, started=time.strftime("%Y-%m-%d %H:%M"),
                element=(element if hexmesh else "TET10"), mesher=mesher, elements=len(tets), ngp=ngp, host_info=host_info,
                linsolve=os.environ.get("FE_LINSOLVE", "direct"), solver_text=solver_text(an, n_steps, mesh_text),
                **(dict(n_gauss=int(mesh.n_gauss), layers=int(mesh.n_layers), sj_min=float(mesh.quality["sj_min"]), n_collapsed=int(mesh.quality["n_collapsed"]),
                        tips=getattr(mesh, "tips", "split"), step_wall_slaves=len(step_wall_rows(mesh)) // 3,
                        mesh_profile=getattr(mesh, "profile", {}).get("profile", "default"),
                        l_e_mesh=float(getattr(mesh, "profile", {}).get("l_e", l_e))) if hexmesh else {}))
    meta_path, steps_path = out / f"{name}_nl_meta.json", out / f"{name}_nl_steps.npz"
    (out / f"{name}_nl_case.json").write_text(json.dumps(case, indent=1))

    load_rec = []
    # the record of the rovings and of the cracked volume (20 Nov 2026, the Hex20R / TET10 comparison: where the textile ruptures, warp or
    # weft, and when the concrete first cracks, in measures that do not depend on the element): every piece's midpoint, direction and the
    # step of its rupture, its strain per step (<name>_nl_rovings.npz); the share of the concrete volume at cracked integration points
    # (Cementitious2: a fixed crack, M7: a microplane stretched past f_t / E) in curve["cracked_volume"]
    pieces = piece_table(bars, float(an.get("piece", 10.0))) if getattr(reinf, "piece_mid", None) is None else \
        dict(mid=np.asarray(reinf.piece_mid, float), weft=np.asarray(reinf.piece_weft, bool))     # host pieces: their own table
    if len(pieces["mid"]) != reinf.n_pieces:
        pieces = None
    rov = dict(broken_step=-np.ones(reinf.n_pieces, int), strain=[])
    gp_vol = gauss_volumes(X, tets, element, ngp)                   # (T, g): the volume of every integration point

    def on_step(s, u, state, rf, sig_gp, hist):
        u_all, u = u, u[:n3]
        U = u.reshape(-1, 3)
        if hexmesh:                                               # the strains of the points of the Hex20/Hex27 rule
            if element == "HEX27":
                from . import hex27 as hx
            else:
                from . import hex20 as hx
            eps_gp = hx.gauss_strain(X, tets, u, mesh.n_gauss)
        else:
            eps_gp = nl.green_strains(X, tets, u) if gnl else el.gauss_strains(X, tets, u)     # a rotation is no strain in a large-displacement run
        eps_e = np.asarray(eps_gp).mean(axis=1)
        e1_el, e3_el = el.principal_strains(eps_e)
        if not light:
            eps_n, sig_n = skin_law.step(eps_gp)                          # smooth: patch fit of the strains, the law at the node (SkinLaw)
            s1, s3, vm = el.principal_and_vm(sig_n); s2 = sig_n[:, :3].sum(1) - s1 - s3
            e1, e3 = el.principal_strains(eps_n); e2 = eps_n[:, :3].sum(1) - e1 - e3
            steps["u"].append(U[idx].astype(np.float32))
            for k, v in (("sigma_1", s1), ("sigma_2", s2), ("sigma_3", s3), ("sigma_vM", vm), ("eps_1", 1e3 * e1), ("eps_2", 1e3 * e2), ("eps_3", 1e3 * e3)):
                steps[k].append(v.astype(np.float32))
            steps["w_cr"].append((np.maximum(e1 - f_t / E, 0.0) * skin_law.h).astype(np.float32))      # the crack opening at the band of the node
            steps["eta_c"].append((np.maximum(-e3, 0.0) / eps_c1).astype(np.float32))
        curve["eps_c"].append(float(np.maximum(-e3_el, 0.0).max()))
        cr = state["has"] if "has" in state and not state.get("own") else (np.asarray(state["kt"])[..., 0] > f_t / E)
        curve.setdefault("cracked_volume", []).append(float((gp_vol * cr).sum() / gp_vol.sum()))
        if rf is not None and rf.n_pieces:
            new = rf.broken & (rov["broken_step"] < 0); rov["broken_step"][new] = s
            rov["strain"].append(rf.strain(u_all).astype(np.float32))       # u_all: with bond="slip" the strain reads the slips
            if pieces is not None:
                np.savez(out / f"{name}_nl_rovings.npz", mid=pieces["mid"].astype(np.float32), weft=pieces["weft"], area=rf.A, broken_step=rov["broken_step"],
                         strain=np.stack(rov["strain"]), w=np.asarray(curve["w"] + [float(hist["lam"][-1] * w_imp) if w_imp > 0 else 0.0]))
        lam = hist["lam"][-1]
        curve["lam"].append(float(lam)); curve["w"].append(float(lam * w_imp) if w_imp > 0 else float(-U[:, 2].min()))
        curve["w_max"].append(float(-U[:, 2].min()))
        curve["F"].append(float(hist["reaction"][-1]))
        curve["iters"].append(int(hist["iters"][-1])); curve["resid"].append(float(hist["resid"][-1])); curve["broken"].append(int(hist["broken"][-1]))
        curve["eps_r"].append(float(rf.strain(u_all)[~rf.broken].max()) if (~rf.broken).any() else 0.0); curve["seconds"].append(time.time() - t0)
        if getattr(rf, "bond", "perfect") == "slip":                  # the largest slip of a roving node [mm]
            curve.setdefault("slip_max", []).append(float(np.abs(rf.slip(u_all)).max()))
        note = ""
        if beam is not None:                                       # the beam: the share of the loaded area still in contact, the push of every node
            push_rows = beam.force(u_all)
            share = float(load_area[push_rows > 0].sum() / load_area.sum())
            curve.setdefault("load_contact", []).append(share)
            load_rec.append(push_rows.astype(np.float32))
            np.savez(out / f"{name}_rec_load.npz", nodes=load_nodes, X=X[load_nodes], area=load_area, push=np.stack(load_rec),
                     w=np.asarray(curve["w"]), F=np.asarray(curve["F"]))
            note = f", beam in contact on {100 * share:.0f} % of the loaded area"
        if plate_springs:
            on = [float(q.area[q.force(u_all) > 0].sum() / q.area.sum()) for q in plate_springs]
            curve.setdefault("support_contact", []).append(on)
            note += ", plates in contact on " + "/".join(f"{100 * x:.0f}" for x in on) + " % of the strips"
        if bolts:
            b_rows, c_state = bolt_state(mesh, bolts, bolt_mat, springs, u_all, lam * fext + (f0 if f0 is not None else 0.0))
            for k, v in (("N_b", max(abs(b["N"]) for b in b_rows)), ("V_b", max(b["V"] for b in b_rows)), ("sigma_b", max(b["sigma_vM"] for b in b_rows)),
                         ("p_bear", max(pl["p_bear_max"] for b in b_rows for pl in b["plates"].values())), ("p_c", c_state.get("p_max", 0.0)),
                         ("overlap", max([c_state.get("gap_max", 0.0)] + [float(max(q.overlap(u_all).max(), 0.0)) for q in extra["springs"] if q is not beam and not any(q is r for r in plate_springs)])),
                         ("closed", c_state.get("closed", 0))):
                curve.setdefault(k, []).append(float(v))
            if not light:
                joints["bolts"].append(b_rows); joints["contact"].append(c_state)
            note += f", V_b {curve['V_b'][-1] / 1e3:.2f} kN, p_c {curve['p_c'][-1]:.1f} MPa"
        if not light:
            np.savez(steps_path, **{k: np.stack(v) for k, v in steps.items()})
            if bolts:
                (out / f"{name}_nl_joints.json").write_text(json.dumps(joints))
        meta_path.write_text(json.dumps(dict(meta, curve=curve, seconds=time.time() - t0)))
        F, w = curve["F"][-1], curve["w"][-1]
        tick(10 + 88 * s / n_steps, f"step {s} of {n_steps}: w {w:.2f} mm, F {F / 1e3:.2f} kN, residual {100 * curve['resid'][-1]:.1f} %, {curve['broken'][-1]} roving pieces broken" + note,
             step=s, n_steps=n_steps)
        if w_imp == 0 and len(curve["resid"]) >= 2 and min(curve["resid"][-2:]) > 0.5:     # force control past the peak: two steps out of equilibrium
            return True
        n_stop = int(an.get("stop_after", STOP_AFTER))                     # n steps in a row without equilibrium: the rest would not converge either
        if n_stop > 0 and len(curve["resid"]) >= n_stop and min(curve["resid"][-n_stop:]) > NO_EQUILIBRIUM and s < n_steps:
            why = (f"stopped at step {s} of {n_steps}: the last {n_stop} steps did not converge (residual above {100 * NO_EQUILIBRIUM:g} %, "
                   f"from {100 * min(curve['resid'][-n_stop:]):.0f} to {100 * max(curve['resid'][-n_stop:]):.0f} %), so the run ends here; "
                   f"the last step in equilibrium is step {s - n_stop} at w {curve['w'][-n_stop - 1]:.2f} mm" if len(curve["w"]) > n_stop else "")
            meta["stop_reason"] = why; log(f"[{hms(time.time() - t0)}] {why}", flush=True); tick(10 + 88 * s / n_steps, why, step=s, n_steps=n_steps)
            meta_path.write_text(json.dumps(dict(meta, curve=curve, seconds=time.time() - t0)))
            return True
    on_step.want_hist = True

    def force_of(f_int, lam):
        """The force the imposed displacement needs, as in the linear run: the residual with the tie forces handed on
        to the dofs that carry them (fesolver.run.solve_load), the vector sum over the imposed nodes (fesolver.run,
        run_case); the resultant of the ramped loads under force control."""
        if w_imp == 0:
            return lam * F_ext
        if beam is not None:                                      # what the beam node takes from its springs: the sum of the pushes
            return float(-f_int[nb + 2])
        r = f_int - lam * fext - (f0 if f0 is not None else 0.0)
        # (27 Nov 2026) r also holds the dofs added after the mesh (the hinged plates, the bolts), the tie map Wf only the mesh's:
        # an imposed displacement with hinged plates (the WB2.0 paper runs) failed here on the shapes; the push-only beam never came here
        full = (r[:Wf_t.shape[0]] + Wf_t @ r[slaves_t])[:n3]
        return float(np.linalg.norm(sum(node_constraint_force(basis[int(P)], full[3 * int(P):3 * int(P) + 3]) for P in imposed)))
    is_fixed = np.zeros(n_all, bool); is_fixed[sysm["fixed"]] = True
    tied = ~is_fixed[sysm["slaves"]]; slaves_t = sysm["slaves"][tied]; Wf_t = sysm["Wf"][tied].T.tocsr()
    imposed, basis = sysm["imposed_nodes"], sysm["imposed_basis"]
    if not light:
        np.savez(out / f"{name}_nl_skin.npz", nodes=skin["nodes"], node_module=skin["node_module"], tris=skin["tris"], tri_module=skin["tri_module"], tri_facet=skin["tri_facet"],
                 edges=skin["edges"], mesh_edges=skin["mesh_edges"])
    setup_mark("rovings, solver set-up")
    meta["setup_seconds"] = time.time() - t0
    meta["setup_parts"] = {k: round(b - a, 3) for (_, a), (k, b) in zip(_marks, _marks[1:])}
    meta["machine"] = machine_info()                # the geometry, the mesh, the fit of the constants, the constraints, the rovings
    tick(10, f"solving: {len(tets)} {el_name}, {reinf.n_pieces} roving pieces, {T.shape[1]} retained dofs of {n_all}"
         + (f", {len(bolts)} bolts, {sum(q.n_rows for q in extra['springs'])} unilateral nodes" if bolts else ""), step=0, n_steps=n_steps)
    log(f"[{hms(time.time() - t0)}] solver: " + solver_text(an, n_steps, mesh_text), flush=True)
    # path following and the band per Gauss point (user, 28 Nov 2026: "add path following past the peak", "crack band per Gauss point
    # for Hex27"): analysis.control None (the load factor of every step given, as before) or "arclength", analysis.arc its options
    # (nonlinear.solve), analysis.band "element" (as before) or "point"; both in the meta of the run
    meta["control"] = an.get("control") or "given"; meta["band"] = str(an.get("band", "element"))
    nl.solve(X, tets, law, {}, fext=fext, f0=f0, reinf=reinf, n_steps=n_steps, schedule=schedule, max_iter=int(an.get("max_iter", 40)), tol=float(an.get("tol", 5e-2)),
             control=an.get("control"), arc=an.get("arc"), band=str(an.get("band", "element")),
             update_tangent=sv["update_tangent"], tangent=sv["tangent"], ls=sv["ls"], criteria=sv["criteria"], substep=sv["substep"],
             accel=sv["accel"], stop_factor=sv["stop_factor"], jfnk_opts=(an.get("solver") or {}).get("jfnk"),
             **({"consistent_opts": (an.get("solver") or {})["consistent"]} if (an.get("solver") or {}).get("consistent") else {}),   # 29 Nov 2026
             relax=1.0, ngp=ngp, implicit=sv["implicit"], constraint=dict(T=T, g=g), reaction_fn=force_of, on_step=on_step, extra=extra, geometry=geometry,
             follow_springs=bool(an.get("follow_contact", False)), **({"element": element} if hexmesh else {}),
             log=(lambda s: log(s, flush=True)) if verbose else (lambda s: None))
    meta_path.write_text(json.dumps(dict(meta, curve=curve, seconds=time.time() - t0, done=True)))
    if not light:
        export(name, out)
    tick(100, "done", step=len(curve["F"]), n_steps=n_steps)
    return name


def export(name, out_dir):
    """<name>_results.json and the explorer page from the saved steps, one case per step, with the force against the
    deflection in the meta; the page of a stopped run ends at its last step."""
    from .explorer import export_explorer
    from .results import Case, Results
    out = Path(out_dir)
    meta = json.loads((out / f"{name}_nl_meta.json").read_text())
    S = np.load(out / f"{name}_nl_steps.npz"); K = np.load(out / f"{name}_nl_skin.npz")
    curve, an, case = meta["curve"], meta["analysis"], meta["case"]
    bolted = bool(meta.get("bolts"))
    J = json.loads((out / f"{name}_nl_joints.json").read_text()) if bolted and (out / f"{name}_nl_joints.json").exists() else dict(bolts=[], contact=[])
    lawname = {"c2": "Cementitious2", "m7": "M7"}[an["law"]]
    defs = dict(sigma_1=("MPa", True, "largest principal stress σ₁"), sigma_2=("MPa", True, "middle principal stress σ₂"),
                sigma_3=("MPa", True, "smallest principal stress σ₃"), sigma_vM=("MPa", False, "von Mises stress σ_vM"),
                eps_1=("‰", True, "largest principal strain ε₁"), eps_2=("‰", True, "middle principal strain ε₂"), eps_3=("‰", True, "smallest principal strain ε₃"),
                w_cr=("mm", False, "crack opening (ε₁ − f_t/E) h of the element's band"), eta_c=("-", False, "compressive strain over the peak strain ε_c1"))
    cases = []
    for i in range(len(curve["F"])):
        F, w = curve["F"][i], curve["w"][i]
        fields = {k: dict(values=S[k][i], unit=u, signed=sg, label=lab) for k, (u, sg, lab) in defs.items() if k in S.files}   # older runs lack sigma_2, sigma_vM, eps_2
        scalars = [dict(name="F", value=F / 1e3, unit="kN", note="force conjugate to the imposed displacement" if meta["w_imposed"] > 0 else "resultant of the force loads"),
                   dict(name="w", value=w, unit="mm", note="imposed displacement" if meta["w_imposed"] > 0 else "largest downward deflection"),
                   dict(name="w_max", value=curve["w_max"][i], unit="mm", note="largest downward deflection"),
                   dict(name="sigma_1,max", value=float(S["sigma_1"][i].max()), unit="MPa", note="largest principal stress at the skin"),
                   dict(name="sigma_3,min", value=float(S["sigma_3"][i].min()), unit="MPa", note="smallest principal stress at the skin"),
                   dict(name="w_cr,max", value=float(S["w_cr"][i].max()), unit="mm", note="largest crack opening at the skin"),
                   dict(name="eta_c,max", value=float(S["eta_c"][i].max()), unit="-", note="largest compressive strain over ε_c1 at the skin"),
                   dict(name="eps_r,max", value=100 * curve["eps_r"][i], unit="%", note="largest strain of the unbroken roving pieces"),
                   dict(name="broken", value=curve["broken"][i], unit="pieces", note="roving pieces broken"),
                   dict(name="residual", value=curve["resid"][i], unit="-", note="relative residual of the step (the limit is 0.05)"),
                   dict(name="iterations", value=curve["iters"][i], unit="-", note="iterations of the step")]
        b_rows = J["bolts"][i] if i < len(J["bolts"]) else []
        c_state = dict(J["contact"][i], slip_max=None, passes=0, unsettled=0, penalty=meta["bolt"]["penalty"]) if i < len(J["contact"]) and J["contact"][i] else {}
        if bolted and "N_b" in curve:
            scalars += [dict(name="N_b,max", value=curve["N_b"][i] / 1e3, unit="kN", note="largest shank force in magnitude (tension positive)"),
                        dict(name="V_b,max", value=curve["V_b"][i] / 1e3, unit="kN", note="largest shank shear"),
                        dict(name="sigma_b,max", value=curve["sigma_b"][i], unit="MPa", note=f"largest von Mises stress of a shank, (|N|/A + M/W)^2 + 3 (V/A)^2; f_yb = {meta['bolt']['f_yb']:g} MPa"),
                        dict(name="p_bear,max", value=curve["p_bear"][i], unit="MPa", note="largest bearing pressure of a shank on its hole wall"),
                        dict(name="p_c,max", value=curve["p_c"][i], unit="MPa", note=f"largest contact pressure; {int(curve['closed'][i])} slave nodes closed"),
                        dict(name="overlap", value=curve["overlap"][i], unit="mm", note=f"largest overlap left by the one-sided springs (penalty {meta['bolt']['penalty']:g} E/h per area)")]
        cases.append(Case(f"step {i + 1}: w {w:.2f} mm, F {F / 1e3:.2f} kN", f"{lawname}, {an.get('set') or 'material of the case'}", S["u"][i], fields, scalars,
                          meta["supports"], meta["loads"], bolts=b_rows, contact=c_state))
    m = dict(mock=False, kind=meta["kind"], instructions=[], assembly=case.get("assembly", "unit"), tie=meta.get("tie") or case.get("tie") or "nts", nonlinear=True, solver=lawname, analysis=an,
             bolts=len(meta.get("bolts") or []),
             curve=dict(w=curve["w"], F=curve["F"], resid=curve["resid"], broken=curve["broken"]), mesh=dict(l_e=meta["l_e"], nodes=meta["nodes"], tets=meta["tets"], dofs=meta["dofs"], retained=meta["retained"],
                                                                                                              **({k: meta[k] for k in ("element", "mesher", "elements", "n_gauss", "layers", "tips") if k in meta} if meta.get("element") == "HEX20" else {})),
             model=_model_rows_nl(meta, case, an, lawname),
             date=time.strftime("%Y-%m-%d"), name=name, seconds=round(meta["seconds"], 1),
             note=f"{lawname}, {meta['rovings']} roving segments, l_e = {meta['l_e']:g} mm" + (f", {len(meta['bolts'])} bolts, {meta['tie']} interface" if bolted else "")
                  + f", {len(cases)} of {meta['n_steps']} steps, {hms(meta['seconds'])}" + (f"; {meta['stop_reason']}" if meta.get("stop_reason") else ""))
    r = Results(K["nodes"], K["node_module"], K["tris"], K["tri_module"], K["tri_facet"], K["edges"], meta["modules"], meta["pairs"], cases,
                dict(E=an["E"], nu=an["nu"], f_t=an["f_t"], f_c=an["f_c"], G_F=an["G_F"], E_r=an["E_r"], f_ru=an["f_ru"], **({"bolt": meta["bolt"]} if bolted else {})), m,
                mesh_edges=K["mesh_edges"], bolts=meta.get("bolts") or [])
    r.save(out / f"{name}_results.json")
    export_explorer(r, out / f"{name}_explorer.html")
    return r



def _model_rows_nl(meta, case, an, lawname):
    """The side table of the explorer for a nonlinear run (results.model_rows)."""
    from .results import describe_geometry, describe_supports_loads, model_rows
    law = (f"{lawname}, both laws made equivalent at the bands of this mesh (docs/material_equivalence.md): E {an['E']:g} MPa, ν {an.get('nu', 0.2):g}, "
           f"f_t {an['f_t']:g} MPa, f_c {an['f_c']:g} MPa, G_F {an['G_F']:g} N/mm; crack band {meta['bands'][0]:.1f} to {meta['bands'][2]:.1f} mm" + (" (V^(1/3) of each hexahedron)" if meta.get("element") == "HEX20" else "")
           + ("; cracked concrete loses capacity: compressive strength f_c/(0.8 + 170 ε₁) ≥ 0.45 f_c, no tension past the compressive peak" if an.get("law") == "c2" else ""))
    reinf = (f"embedded truss pieces of {an.get('piece', 10):g} mm ({meta['rovings']} roving segments, {meta['pieces']} pieces), perfect bond: "
             f"warp {an['A_warp']:g} mm², weft {an['A_weft']:g} mm², E_r {an['E_r']:g} MPa, " + (f"rupture at f_ru {an['f_ru']:g} MPa" + (f", gradual over an opening of {float(an['rupture_w']):g} mm" if float(an.get("rupture_w", 0.0)) > 0 else "")
                                                                       if an.get("rupture", True) else "no rupture"))
    inter = ("" if len(meta["modules"]) == 1 else {"nts": "bonded, node to surface ties", "mortar": "bonded, mortar ties",
             "contact": "frictionless contact as one-sided springs"}.get(meta.get("tie"), meta.get("tie")) if not isinstance(meta.get("tie"), dict)
             else f"the corner modules in frictionless contact on the pads (one-sided springs), {sum(v == 'contact' for v in meta['tie'].values())} pairs; the pads and webs bonded")
    if meta.get("proximity"):
        q = meta["proximity"]
        inter += (f"; every two bodies not bonded in frictionless contact (node to surface, both passes, one-sided springs, {q['rows']} node rows "
                  f"within {q['search']:g} mm; {q['overlap_nodes']} nodes start inside another body, up to {q['overlap_max']:.2f} mm, closed strain-free)")
    if meta.get("bolts"):
        inter += f"; {len(meta['bolts'])} bolts: elastic Timoshenko shanks, bearing of shank and head as one-sided springs ({meta['bolt']['penalty']:g} E/h per area)"
    n, w = meta["n_steps"], meta.get("w_imposed") or 0
    it = (f"incremental, {n} steps" + (f" of displacement control, Δu = {w / n:.3g} mm" if w > 0 else " of load control") +
          f"; Newton iterations with the secant matrix rebuilt every iteration, ATENA's implicit stress update, 4 Gauss points per TET10, "
          f"residual limit {100 * float(an.get('tol', 0.05)):g} %, at most {int(an.get('max_iter', 40))} iterations, a step that does not converge keeps its best iterate"
          + ("; geometrically nonlinear (Total Lagrangian: Green-Lagrange strain, second Piola-Kirchhoff stress, rovings and interface normals follow the deformation)"
             if an.get("geometry") == "nonlinear" else "; geometrically linear (small displacements)"))
    return model_rows(describe_geometry(meta["kind"], case.get("assembly", "unit"), case.get("web"), len(meta["modules"])),
                      f"TET10, l_e {meta['l_e']:g} mm: {meta['nodes']} nodes, {meta['tets']} elements, {meta['dofs']} dofs ({meta['retained']} after the constraints)",
                      law, reinf, inter, describe_supports_loads(case), "cholmod", it, meta.get("seconds")) if meta.get("element") != "HEX20" else \
        model_rows(describe_geometry(meta["kind"], case.get("assembly", "unit"), case.get("web"), len(meta["modules"])),
                   f"swept Hex20{'R' if meta['n_gauss'] == 2 else ''} ({meta['n_gauss']}x{meta['n_gauss']}x{meta['n_gauss']}), {meta['layers']} layers, l_e {meta['l_e']:g} mm: "
                   f"{meta['nodes']} nodes, {meta['elements']} twenty-node hexahedra, {meta['dofs']} dofs ({meta['retained']} after the constraints)",
                   law, reinf, inter, describe_supports_loads(case), "cholmod",
                   it.replace("4 Gauss points per TET10", f"{meta['ngp']} Gauss points ({meta['n_gauss']}x{meta['n_gauss']}x{meta['n_gauss']}) per Hex20, a Jacobian per point"),
                   meta.get("seconds"))

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--export")
    ap.add_argument("--bands", action="store_true")
    a = ap.parse_args(argv)
    if a.export:
        export(a.export, a.out)
        return
    case = json.loads(Path(a.case).read_text())
    if case.get("analysis"):                                  # the implementations chosen on the Solver tab, before the solver is imported
        os.environ.update(computation_env(case["analysis"]))
    if a.bands:
        print(json.dumps(bands_of(case)))
        return
    try:
        run_nl(case, a.out)
    except Exception as e:
        Path(a.out, f"{case.get('name', 'case')}_status.json").write_text(json.dumps(dict(percent=0, stage="failed", error=f"{type(e).__name__}: {e}")))
        raise


if __name__ == "__main__":                       # the workers of the parallel fits import this file
    main()
