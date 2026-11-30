"""Dataset builder: a wbpipe run folder -> one record per design, cached in outputs/cache/<run>/<uid>.npz.

What a wbpipe run keeps per design (wbpipe/solver.py, stage 14):
    solver/results/<uid>_<key>.json   the result: F-w curve with the residual of every step, F_max, limits, failure inputs
    solver/work/design_<uid>_nl_case.json   the FE case (parameters, material, supports, loads, analysis)
    solver/fields/<uid>/skin.npz      surface nodes of the TET10 mesh (skin_of: mesh node index sorted), skin triangles
    solver/fields/<uid>/steps.npz     per step on the skin nodes: u, principal stresses/strains, w_cr, eta_c
    solver/fields/<uid>/rovings.npz   per roving piece: end points p0, p1, warp flag; per step eps [1e-3], sigma, broken
    solver/fields/<uid>/cracks.npz    smeared cracks at the integration points that ever open (not used here: w_cr of the skin
                                      is the nodal crack opening of the same crack band)

The TET10 mesh itself is not stored by the solver. It is generated again from the case (fesolver.mesh.mesh_assembly, the swept TET10 mesh since 27 Nov 2026)
and accepted if every stored skin node has its own regenerated skin node within MATCH_TOL l_e (one-to-one; mesh_match_mm is
the largest distance, 0 when gmsh numbers and places the nodes alike); otherwise the record keeps the skin alone
(mesh_ok False) and the graph falls back to the skin. The pilot: 11 designs exact, 1 within 0.43 mm (l_e 22.5 mm).
For the campaign the solver should store the mesh (X, tets) once per design, so this step disappears.

Record (all arrays numpy, float32 where large):
    theta      design vector (THETA order), plus the full case parameters in the meta JSON
    curve      w [mm], F [kN], resid per raw step; conv = indices of the steps in equilibrium (residual <= 10 %)
    mesh       X (N, 3), tets (T, 10), skin (S,) mesh index of every skin node, support / load flag per mesh node
    fields     u (n_steps, S, 3), w_cr (n_steps, S), eta_c (n_steps, S) on the skin nodes
    rovings    p0, p1 (R, 3), warp (R,), eps (n_steps, R) [1e-3], broken (n_steps, R), host tet and barycentric coordinates
    flat       xi (N, 2), zeta (N,), face (N,) of every mesh node; xi_rov (R, 2) of every roving midpoint (unfold.TextileMap)
"""
from __future__ import annotations

import glob
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

from .paths import CACHE, RUNS, add_thesis_packages, hms

THETA = ("a", "b", "gamma", "e_x", "e_y", "h")          # the design variables of the module (c follows from a and gamma)
CONVERGED = 0.10                                        # wbpipe NO_EQUILIBRIUM
BUILDER_VERSION = "2"                                   # bump when the record layout changes: every cache is rebuilt
MATCH_TOL = 0.05                                        # regenerated skin accepted if every stored skin node is within 0.05 l_e of its own node


# ----------------------------------------------------------------------------------------------------------- run folder
def pick_result(run_dir: Path, uid: str) -> dict:
    """The result of a design whose fields are on disk: a design solved several times (solver code or settings changed) has
    several result files; the one with the three crack directions (the current recorder), then the most steps, then the newest."""
    best = None
    for f in glob.glob(str(run_dir / "solver" / "results" / f"{uid}_*.json")):
        r = json.loads(Path(f).read_text())
        if not r.get("ok") or not r.get("fields") or not r.get("curve"):
            continue
        n_fields = np.load(Path(r["fields"]) / "steps.npz")["u"].shape[0] if (Path(r["fields"]) / "steps.npz").exists() else -1
        if n_fields != len(r["curve"]["w"]):
            continue                                    # the fields on disk belong to another solve of this design
        rank = ((r.get("crack_dirs") or 0), len(r["curve"]["w"]), Path(f).stat().st_mtime)
        if best is None or rank > best[0]:
            best = (rank, r, f)
    if best is None:
        raise FileNotFoundError(f"no result with matching fields for design {uid} in {run_dir}")
    r = dict(best[1]); r["_result_file"] = best[2]
    return r


def designs_of(run_dir: Path) -> list[str]:
    return sorted(p.name for p in (run_dir / "solver" / "fields").iterdir() if (p / "steps.npz").exists())


def case_of(run_dir: Path, uid: str) -> dict:
    return json.loads((run_dir / "solver" / "work" / f"design_{uid}_nl_case.json").read_text())


# ----------------------------------------------------------------------------------------------------------- geometry
def module_and_mesh(case: dict, with_mesh: bool = True):
    """The parametric module and its TET10 mesh as fesolver.nlrun builds them (read-only use of fesolver)."""
    add_thesis_packages()
    import fesolver.real_assembly as ra
    from fesolver.geometry import apply_lines, build_module, resolve_instructions
    mat = dict(case.get("material") or {})
    mod = build_module({**(case.get("parameters") or {}), **{k: mat[k] for k in ("l_x", "l_y", "n_layers") if k in mat}})
    if not with_mesh:
        return mod, None, None
    from fesolver.mesh import mesh_assembly
    from fesolver.run import skin_of
    solids = apply_lines(ra.case_solids(case, mod, case.get("kind", "TMSE"), resolve_instructions(case.get("assembly", "unit")))[0], case)
    mesh = mesh_assembly(solids, float(case.get("mesh_size", mod.h)), hole_size=case.get("hole_size"))
    skin = skin_of(mesh, {s["index"]: s for s in solids})
    return mod, mesh, skin


def bc_flags(case: dict, mesh, tol: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Per mesh node: on a support line (within tol mm), on a loaded face (the faces of the imposed deflection)."""
    X = np.asarray(mesh.nodes, float)
    sup = np.zeros(len(X), bool)
    for s in case.get("supports", []):
        a, b = (np.asarray(p, float) for p in s["line"])
        ab = b - a; t = np.clip(((X - a) @ ab) / max(ab @ ab, 1e-30), 0, 1)
        sup |= np.linalg.norm(X - (a + t[:, None] * ab), axis=1) <= tol
    load = np.zeros(len(X), bool)
    for e in case.get("loads", []):
        if e.get("type") != "displacement":
            continue
        for m, fi in e.get("facets", []):
            t6 = mesh.facet_tris.get((int(m), int(fi)))
            if t6 is not None:
                load[np.unique(t6)] = True
    return sup, load


def locate(X: np.ndarray, tets: np.ndarray, P: np.ndarray, k: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Host tetrahedron and barycentric coordinates of the points P (straight-edged TET10: the map from the corners is affine).
    The candidates are the k elements with the nearest centroids; a point found in none takes the candidate with the largest
    smallest barycentric coordinate (it lies on a face, within rounding)."""
    from scipy.spatial import cKDTree
    C = X[tets[:, :4]]                                          # (T, 4, 3)
    tree = cKDTree(C.mean(1))
    _, cand = tree.query(P, k=min(k, len(tets)))
    M = np.concatenate([C[cand][..., :3, :] - C[cand][..., 3:4, :]], axis=-2)   # (n, k, 3, 3) rows: X_a - X_4
    rhs = P[:, None, :] - C[cand][..., 3, :]
    lam = np.linalg.solve(np.swapaxes(M, -1, -2), rhs[..., None])[..., 0]       # (n, k, 3)
    bary = np.concatenate([lam, 1 - lam.sum(-1, keepdims=True)], axis=-1)
    j = bary.min(-1).argmax(1)
    i = np.arange(len(P))
    return cand[i, j], bary[i, j]


# ----------------------------------------------------------------------------------------------------------- record
def _stamp(run_dir: Path, uid: str, r: dict) -> str:
    h = hashlib.sha256(BUILDER_VERSION.encode())
    h.update(Path(r["_result_file"]).name.encode())
    for f in ("skin.npz", "steps.npz", "rovings.npz"):
        p = Path(r["fields"]) / f
        h.update(f"{f}:{p.stat().st_size}:{int(p.stat().st_mtime)}".encode())
    return h.hexdigest()[:16]


def build_record(run_dir: Path, uid: str) -> tuple[dict, dict]:
    """Arrays and meta of one design (see the module doc)."""
    from .unfold import TextileMap
    t0 = time.time()
    r = pick_result(run_dir, uid)
    case = case_of(run_dir, uid)
    fd = Path(r["fields"])
    K, S, R = np.load(fd / "skin.npz"), np.load(fd / "steps.npz"), np.load(fd / "rovings.npz")
    mod, mesh, skin = module_and_mesh(case)
    tm = TextileMap.from_module(mod)
    X = np.asarray(mesh.nodes, float); tets = np.asarray(mesh.tets, np.int64)
    # the stored skin node j is the regenerated skin node nn[j] (same order when gmsh numbers alike, else a permutation)
    from scipy.spatial import cKDTree
    dist, nn = cKDTree(skin["nodes"]).query(K["nodes"])
    match = float(dist.max())
    bijective = len(np.unique(nn)) == len(nn) == len(skin["nodes"])
    mesh_ok = bijective and match <= MATCH_TOL * float(case.get("mesh_size", 22.5))
    if not mesh_ok:                                            # the solver or gmsh changed since the run: keep the skin alone
        X, tets, skin_index = np.asarray(K["nodes"], float), np.zeros((0, 10), np.int64), np.arange(len(K["nodes"]))
        sup = np.zeros(len(X), bool); load = np.zeros(len(X), bool)
    else:
        skin_index = np.asarray(skin["index"], np.int64)[nn]
        sup, load = bc_flags(case, mesh)
    xi, zeta, face = tm.to_flat(X)
    mid = 0.5 * (R["p0"] + R["p1"])
    xi_rov, zeta_rov, _ = tm.to_flat(mid)
    if mesh_ok:
        host, bary = locate(X, tets, mid)
    else:
        host, bary = -np.ones(len(mid), np.int64), np.zeros((len(mid), 4))
    from wbpipe.failure import classify                          # noqa: E402  (wbpipe on the path through add_thesis_packages)
    c = r["curve"]
    resid = np.asarray(c["resid"], float)
    conv = np.flatnonzero(resid <= CONVERGED)
    p = case["parameters"]
    arrays = dict(
        theta=np.array([float(p[k]) for k in THETA]),
        w=np.asarray(c["w"], float), F=np.asarray(c["F_kN"], float), resid=resid, conv=conv,
        X=X.astype(np.float32), tets=tets.astype(np.int32), skin=skin_index.astype(np.int32),
        support=sup, load=load, skin_tris=np.asarray(K["tris"], np.int32),
        u=S["u"].astype(np.float32), w_cr=S["w_cr"].astype(np.float32), eta_c=S["eta_c"].astype(np.float32),
        p0=R["p0"].astype(np.float32), p1=R["p1"].astype(np.float32), warp=R["warp"].astype(np.int8),
        eps=R["eps"].astype(np.float32), broken=R["broken"].astype(np.int8),
        host=host.astype(np.int32), bary=bary.astype(np.float32),
        xi=xi.astype(np.float32), zeta=zeta.astype(np.float32), face=face.astype(np.int16),
        xi_rov=xi_rov.astype(np.float32), zeta_rov=zeta_rov.astype(np.float32),
    )
    cls = classify(r)
    meta = dict(uid=uid, run=run_dir.name, result_file=Path(r["_result_file"]).name, fesolver=r.get("fesolver"), law=r.get("law"),
                parameters=p, material=case.get("material"), mesh_size=case.get("mesh_size"), n_steps=int(len(c["w"])),
                last_equilibrium=int(conv[-1] + 1) if len(conv) else 0, F_max=float(r["F_kN"]), w_peak=float(r["w_mm"]),
                mode=cls.get("mode", "n/a"), mode_label=cls.get("label", ""), failed=r.get("failed"), w_end=r.get("w_end"),
                mesh_ok=bool(mesh_ok), mesh_match_mm=match, nodes=int(len(X)), tets=int(len(tets)), skin_nodes=int(len(skin_index)),
                rovings=int(len(mid)), roving_zeta_max=float(np.abs(zeta_rov).max()), host_bary_min=float(bary.min()) if mesh_ok else None,
                unfold_fit_residual=tm.fit_residual, textile_t=tm.t, flat_half=tm.flat_half.tolist(),
                l_x=float(case["material"].get("l_x", 12.7)), l_y=float(case["material"].get("l_y", 12.7)),
                seconds=time.time() - t0, fe_seconds=r.get("seconds"), result=r)
    return arrays, dict(meta, textile_map=tm)


def load_design(run: str, uid: str, recalculate: bool = False, run_root: Path = RUNS, cache: Path = CACHE, log=print) -> tuple[dict, dict]:
    """The record of one design, from the cache unless recalculate (or the source files changed)."""
    run_dir = Path(run_root) / run
    out = Path(cache) / run; out.mkdir(parents=True, exist_ok=True)
    r = pick_result(run_dir, uid)
    stamp = _stamp(run_dir, uid, r)
    fa, fm = out / f"{uid}.npz", out / f"{uid}_meta.pkl"
    if fa.exists() and fm.exists() and not recalculate:
        meta = pickle.loads(fm.read_bytes())
        if meta.get("stamp") == stamp:
            z = np.load(fa)
            return {k: z[k] for k in z.files}, meta
    arrays, meta = build_record(run_dir, uid)
    meta["stamp"] = stamp
    np.savez_compressed(fa, **arrays)
    fm.write_bytes(pickle.dumps(meta))
    (out / f"{uid}_meta.json").write_text(json.dumps({k: v for k, v in meta.items() if k not in ("textile_map", "result")}, indent=1, default=str))
    log(f"  record {uid}: {meta['nodes']} nodes, {meta['tets']} TET10, {meta['rovings']} roving pieces, {meta['n_steps']} steps, "
        f"mesh match {meta['mesh_match_mm']:.1e} mm, mode {meta['mode']}, {hms(meta['seconds'])}")
    return arrays, meta


def load_cached_run(run: str, cache: Path = CACHE) -> list[tuple[dict, dict]]:
    """The records of a run from the cache alone, in the order of designs_of (sorted by uid). For a machine that holds the
    cache and not the run folder (CLAIX: 07_surrogates/outputs/cache is copied, the 3 GB of solver fields are not). The stamps cannot
    be compared with the source files there, so the cache is taken as it is."""
    out = Path(cache) / run
    recs = []
    for fm in sorted(out.glob("*_meta.pkl")):
        meta = pickle.loads(fm.read_bytes())
        z = np.load(out / f"{meta['uid']}.npz")
        recs.append(({k: z[k] for k in z.files}, meta))
    if not recs:
        raise FileNotFoundError(f"neither the run folder of {run!r} nor cached records in {out}")
    return recs


def load_run(run: str = "pilot_m7", recalculate: bool = False, log=print, **kw) -> list[tuple[dict, dict]]:
    t0 = time.time()
    run_dir = Path(kw.get("run_root", RUNS)) / run
    if not (run_dir / "solver" / "fields").exists():
        if recalculate:
            raise FileNotFoundError(f"recalculate needs the run folder {run_dir}, which is not on this machine")
        recs = load_cached_run(run, kw.get("cache", CACHE))
        log(f"dataset {run}: {len(recs)} designs read from the cache (run folder not on this machine, stamps not compared), {hms(time.time() - t0)}")
        return recs
    uids = designs_of(run_dir)
    recs = [load_design(run, u, recalculate, log=log, **kw) for u in uids]
    ok = [m for _, m in recs if m["mesh_ok"]]
    log(f"dataset {run}: {len(recs)} designs, TET10 mesh regenerated and matched to the stored skin for {len(ok)} "
        f"({sum(m['mesh_match_mm'] < 1e-6 for m in ok)} node for node, largest distance {max([m['mesh_match_mm'] for m in ok], default=0):.2f} mm), {hms(time.time() - t0)}")
    return recs


# ----------------------------------------------------------------------------------------------------------- curves
def curve_grid(records, dw: float | None = None) -> np.ndarray:
    """Common deflection axis of the campaign: the step of the runs, up to the largest deflection reached."""
    dw = dw or min(float(a["w"][0]) for a, _ in records)
    w_max = max(float(a["w"][-1]) for a, _ in records)
    return dw * np.arange(1, int(round(w_max / dw)) + 1)


def curve_on_grid(a: dict, wg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """F on the common axis from the steps in equilibrium, valid up to the last of them (the run's own end)."""
    c = a["conv"]
    if not len(c):
        return np.zeros(len(wg)), np.zeros(len(wg), bool)
    w = np.r_[0.0, a["w"][c]]; F = np.r_[0.0, a["F"][c]]
    valid = wg <= w[-1] + 1e-9
    return np.where(valid, np.interp(wg, w, F), 0.0), valid


def final_step(a: dict) -> int:
    """The raw step index of the last step in equilibrium: the 'final' state the networks learn."""
    return int(a["conv"][-1])
