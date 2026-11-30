"""The 3-D bending runs of a project for the page: the list, one run in detail, one step of a run.

listing(folder): every run under results/<law>/bend/ with its values, state (done, running, failed), peak, time, the
misfit against the tests' mean, the converged steps, and whether it is a found material or belongs to another geometry.
detail(folder, law, name): the mesh surface (nodes and triangles), the support and load lines, the roving pieces
(each roving cut into ceil(L/step) equal pieces, as nonlinear.Reinforcement does), the steps (deflection, force,
iterations, residual), the material, the mesh sizes and the boundary conditions.
step(folder, law, name, k): the displacement of the surface nodes, the crack strain and the compressive strain of the
element under each surface triangle, the strain and the rupture of each roving piece (from the run's snapshots)."""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import project as pj
from .engine import run_hash

NAME = re.compile(r"^(?P<hash>[0-9a-f]{10})_ft(?P<f_t>[\d.]+)_Gf(?P<G_F>[\d.]+)_Er(?P<E_r>[\d.]+)$")


def _found(folder):
    r = Path(folder) / "results" / "calibration.json"
    if not r.exists():
        return {}
    R = json.loads(r.read_text(encoding="utf-8"))
    return {(m["law"], float(m["f_t"]), float(m["G_F"]), float(m["E_r"])): m["set"] for m in R.get("materials", {}).values()}


def listing(folder):
    folder = Path(folder); P = pj.load(folder); sc = pj.scan(folder, P, full=True)
    k = sc["bending"]; a = P["averaging"]["bending"]
    gm, Fb = (np.asarray(k["mean"]["x"]), np.asarray(k["mean"]["F"])) if k.get("mean") else (None, None)
    found = _found(folder); out = []
    for law in ("m7", "c2"):
        d = folder / "results" / law / "bend"
        if not d.exists():
            continue
        cur = run_hash(P, law)
        stems = sorted({p.stem for p in d.glob("*.log")} | {p.stem for p in d.glob("*.json")})
        for s in stems:
            m = NAME.match(s)
            if not m:
                continue
            v = dict(law=law, name=s, f_t=float(m["f_t"]), G_F=float(m["G_F"]), E_r=float(m["E_r"]), current=m["hash"] == cur)
            j, lg = d / (s + ".json"), d / (s + ".log")
            if j.exists():
                R = json.loads(j.read_text())
                w, F = np.r_[0.0, R["w_mm"]], np.r_[0.0, R["F_N"]]
                rr = np.asarray(R.get("relres", []), float)
                v.update(state="done", F_max=float(F.max()), w_at=float(w[np.argmax(F)]), dt_s=R.get("dt_s"), steps=len(R["w_mm"]),
                         converged=int((rr <= 0.0501).sum()), n_tets=R.get("n_tets"), snap=(d / (s + "_snapshots.npz")).exists())
                if gm is not None:
                    v["misfit"] = float(np.sqrt(np.mean((np.interp(gm, w, F) - Fb) ** 2)) / Fb.max())
            else:
                tail = lg.read_text(errors="replace")[-3000:] if lg.exists() else ""
                v.update(state="failed" if ("Traceback" in tail or "Error" in tail) else ("running" if lg.exists() and time.time() - lg.stat().st_mtime < 600 else "stopped"),
                         error=tail.strip().splitlines()[-1] if "Traceback" in tail else None)
            v["found"] = found.get((law, v["f_t"], v["G_F"], v["E_r"]))
            out.append(v)
    return out


def _paths(folder, law, name):
    d = Path(folder) / "results" / law / "bend"
    if not NAME.match(name):
        raise FileNotFoundError(name)
    return d / (name + ".json"), d / (name + "_snapshots.npz"), d / (name + ".log")


@lru_cache(maxsize=8)
def _load(json_path, mtime):
    R = json.loads(Path(json_path).read_text())
    X = np.asarray(R["nodes"], float); tri = np.asarray(R["surf_tris"], int)
    used = np.unique(tri); remap = -np.ones(len(X), int); remap[used] = np.arange(len(used))
    snap = Path(json_path).with_name(Path(json_path).stem + "_snapshots.npz")
    tri_tet = None
    if snap.exists():
        Z = np.load(snap); tets = Z["tets"][:, :4]
        face = {}
        for e, t in enumerate(tets):
            for q in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                face[tuple(sorted(t[list(q)]))] = e
        tri_tet = np.array([face.get(tuple(sorted(t)), -1) for t in tri])
    return R, X, tri, used, remap, tri_tet


def _pieces(bars, step):
    """The roving pieces of nonlinear.Reinforcement: each bar (p0, p1) cut into ceil(L/step) equal parts."""
    seg, kind = [], []
    for p0, p1 in bars:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float); d = p1 - p0; L = np.linalg.norm(d)
        if L < 1e-9:
            continue
        n = max(1, int(np.ceil(L / step)))
        for k in range(n):
            seg.append(np.r_[p0 + d * k / n, p0 + d * (k + 1) / n]); kind.append("warp" if abs(d[0]) > abs(d[1]) else "weft")
    return np.array(seg), kind


@lru_cache(maxsize=8)
def _piece_weights(json_path, mtime, step):
    """The matrix that gives the displacement of every piece end from the nodal displacements: the shape functions of the host
    element at the end, the tie of the solver (nonlinear._host). So the rovings of the picture move with the concrete they are
    embedded in. Until 13 Nov 2026 an end took the displacement of its nearest node, and on the 30 mm mesh a bent roving was
    drawn as a zigzag."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree
    from .. import nonlinear as nl
    R, X = _load(json_path, mtime)[:2]
    seg, _ = _pieces(R["bars"], step); ends = seg.reshape(-1, 3)
    tets = np.load(Path(json_path).with_name(Path(json_path).stem + "_snapshots.npz"))["tets"]
    tree = cKDTree(X[tets].mean(1))
    rows, cols, vals = [], [], []
    for i, q in enumerate(ends):
        dofs, w = nl._host(X, tets, q, tree=tree)
        rows += [i] * len(w); cols += (np.asarray(dofs) // 3).tolist(); vals += np.asarray(w, float).tolist()
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(ends), len(X)))


def detail(folder, law, name):
    j, snap, lg = _paths(folder, law, name)
    if not j.exists():
        return dict(state="not finished", log=lg.read_text(errors="replace").splitlines()[-40:] if lg.exists() else [])
    R, X, tri, used, remap, tri_tet = _load(str(j), j.stat().st_mtime)
    P = pj.load(folder); m = NAME.match(name); B = P["specimens"]["bending"]
    seg, kind = _pieces(R["bars"], float(np.load(snap)["step"]) if snap.exists() and "step" in np.load(snap).files else 10.0)
    sup, load = np.asarray(R["sup_nodes"], int), np.asarray(R["load_nodes"], int)
    xs = X[sup][:, 0]; left = sup[xs < xs.mean()]; right = sup[xs >= xs.mean()]
    line = lambda ids: X[ids][np.argsort(X[ids][:, 1])].round(3).tolist()   # noqa: E731
    sc = pj.scan(folder, P); k = sc["bending"]
    mat = R.get("material", {})
    return dict(
        state="done", name=name, law=law, values=dict(f_t=float(m["f_t"]), G_F=float(m["G_F"]), E_r=float(m["E_r"])),
        nodes=X[used].round(3).ravel().tolist(), tris=remap[tri].ravel().tolist(),
        supports=dict(left=line(left), right=line(right)), load=line(load), pieces=seg.round(3).ravel().tolist(), piece_kind=kind,
        steps=dict(w=R["w_mm"], F=R["F_N"], iters=R.get("iters", []), relres=R.get("relres", []), broken=R.get("broken", [])),
        mean=k.get("mean"), snap=snap.exists(), dt_s=R.get("dt_s"),
        info=dict(material=dict(law=mat.get("law"), E=mat.get("E"), f_c=P["concrete"]["f_c"], f_t=mat.get("ft"), G_F=mat.get("Gf"), E_r=mat.get("E_r"),
                                f_ru=mat.get("f_ru"), stress_update="implicit (ATENA)" if mat.get("implicit") else "IMPLEX", ngp=mat.get("ngp")),
                  mesh=dict(nodes=len(X), tets=R.get("n_tets"), pieces=R.get("n_bars"), element=P["calibration"]["fe"]["mesh"],
                            element_type="10-node tetrahedron, 4-point rule", rovings="embedded bars, perfect bond, tied to the 10 nodes of the host"),
                  bc=[dict(where="left support line (x = -L/2, z = 0)", what="u_x = u_z = 0; u_y = 0 at its middle node", nodes=int(len(left))),
                      dict(where="right support line (x = +L/2, z = 0)", what="u_z = 0", nodes=int(len(right))),
                      dict(where="load line (x = 0, z = h)", what="u_z = -w imposed in %d steps (0.2 mm to 2 mm, then 2 mm)" % len(R["w_mm"]), nodes=int(len(load)))],
                  geometry=dict(span=B["span"], overhang=B["overhang"], b=B["b"], h=B["h"], warp="%d x %.2f mm2 at %.1f mm" % (B["n_r"], B["A_r"], B["spacing"]),
                                weft="%.2f mm2 at %.1f mm" % (B["A_weft"], B["spacing"]), z_r=B["z_r"])))


def step(folder, law, name, k):
    j, snap, _ = _paths(folder, law, name)
    if not snap.exists():
        return dict(error="this run kept no snapshots")
    R, X, tri, used, remap, tri_tet = _load(str(j), j.stat().st_mtime)
    Z = np.load(snap); n = len(Z["u"]); k = max(0, min(int(k), n - 1))
    u = Z["u"][k].reshape(-1, 3)[used]
    out = dict(k=k, n=n, w=float(R["w_mm"][k]), F=float(R["F_N"][k]), u=u.round(4).ravel().tolist())
    if tri_tet is not None:
        kt = Z["kt"][k] if "kt" in Z.files else None; kc = Z["kc"][k]
        ok = tri_tet >= 0
        if kt is not None:
            out["crack"] = np.where(ok, kt[np.maximum(tri_tet, 0)], 0.0).round(6).tolist()
        out["compress"] = np.where(ok, -kc[np.maximum(tri_tet, 0)], 0.0).round(6).tolist()
    if "er" in Z.files:
        out["piece_strain"] = Z["er"][k].round(6).tolist()
    W = _piece_weights(str(j), j.stat().st_mtime, float(Z["step"]) if "step" in Z.files else 10.0)
    out["piece_u"] = (W @ Z["u"][k].reshape(-1, 3)).round(4).ravel().tolist()          # each piece end moved with its host element
    out["broken"] = Z["broken"][k].astype(int).tolist()
    return out
