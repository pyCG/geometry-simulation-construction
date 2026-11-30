"""Check of the contact of a finished nonlinear run: does any body enter another (user, 18 Nov 2026: "verify the contact, it
is deeply penetrating ... you need to verify the deformation and the nodes").

Two measures on the skin of the run (``<name>_nl_skin.npz``, ``<name>_nl_steps.npz``), at true scale (no deformation factor):

  pairs   every two skin nodes of different bodies at the same point (a conforming mesh puts one on each side of a shared
          surface); for each, the planes the two bodies share there (a skin triangle of one antiparallel to one of the
          other at that node), and the gap g = max over those planes of (u_b - u_a) . n_a, n_a the outward normal of body a.
          A node is inside the other body only when it is behind every shared plane, so g < 0 is the penetration;
  inside  every skin node of a body that lies inside the closed skin of another body (trimesh ``contains``) and its depth,
          the distance to that skin: this also finds bodies that were apart and met during the run.

check(out_dir, name, steps=None) returns dict(pairs=..., steps=[{step, w, gap_min, gap_max, open, inside: [(a, b, n,
depth)]}]); ``report`` prints it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _load(out_dir, name):
    d = Path(out_dir)
    s = np.load(d / f"{name}_nl_skin.npz")
    t = np.load(d / f"{name}_nl_steps.npz")
    return s, t


def coincident_pairs(X, nm, tris, tol=1e-6):
    """(a, b, normals of a's shared planes) for every two skin nodes of different bodies at one point, a in the lower body."""
    from scipy.spatial import cKDTree
    fn = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1), 1e-30)[:, None]
    at = {}
    for ti, tri in enumerate(tris):
        for v in tri:
            at.setdefault(int(v), []).append(ti)
    tree = cKDTree(X)
    out = []
    for a, b in tree.query_pairs(tol, output_type="ndarray"):
        if nm[a] == nm[b]:
            continue
        if nm[a] > nm[b]:
            a, b = b, a
        na = {tuple(np.round(fn[t], 4)) for t in at.get(int(a), [])}
        nb = {tuple(np.round(-fn[t], 4)) for t in at.get(int(b), [])}
        planes = [np.array(n) for n in na & nb]
        if planes:
            out.append((int(a), int(b), np.array(planes)))
    return out


def check(out_dir, name, steps=None, depth_tol=0.01):
    import trimesh
    s, t = _load(out_dir, name)
    X, nm, tris, tm = s["nodes"], s["node_module"], s["tris"][:, :3], s["tri_module"]
    U = t["u"]
    w = t["w"] if "w" in t.files else np.arange(len(U))
    P = coincident_pairs(X, nm, tris)
    steps = range(len(U)) if steps is None else steps
    rows = []
    mods = np.unique(tm)
    for i in steps:
        x = X + U[i]
        g = np.array([max(float((U[i][b] - U[i][a]) @ n) for n in pl) for a, b, pl in P]) if P else np.zeros(1)
        inside = []
        meshes = {m: trimesh.Trimesh(x, tris[tm == m], process=False) for m in mods}
        for a in mods:
            pa = np.unique(tris[tm == a])
            for b in mods:
                if a == b:
                    continue
                vb = np.unique(tris[tm == b]); lo, hi = x[vb].min(0) - 1.0, x[vb].max(0) + 1.0
                c = pa[np.all((x[pa] >= lo) & (x[pa] <= hi), axis=1)]
                if not len(c):
                    continue
                ins = meshes[b].contains(x[c])
                if ins.any():
                    _, d, _ = trimesh.proximity.closest_point(meshes[b], x[c[ins]])
                    deep = d > depth_tol
                    if deep.any():
                        inside.append((int(a), int(b), int(deep.sum()), float(d.max())))
        rows.append(dict(step=int(i), w=float(np.abs(w[i]).max()) if np.ndim(w) else float(w), gap_min=float(g.min()), gap_max=float(g.max()),
                         open=int((g > depth_tol).sum()), inside=inside))
    return dict(pairs=len(P), steps=rows)


def report(R, roles=None):
    print(f"{R['pairs']} coincident node pairs across the bodies")
    for r in R["steps"]:
        ins = ", ".join(f"{a} in {b}: {n} nodes, {d:.3f} mm" for a, b, n, d in r["inside"]) or "none"
        print(f"step {r['step']:3d}: pairs gap min {r['gap_min']:+.4f} mm, open {r['open']}; nodes deeper than 0.01 mm inside another body: {ins}")
