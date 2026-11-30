"""The rows of a mesh convergence (fesolver.calib.jobs.MeshJob) and the stored mesh test of the WB2.0 coupon: per element
size the elements, the misfit against the tests' mean, the force at two deflections, the steps above the residual limit, the
computation time, and on the bending coupon the strain of the compressed face over a gauge at the tests' failure deflection."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import project as pj
from .engine import OUT


def face_strain(npz, w_all, w_fail, gauge=40.0):
    """The compressive strain of the coupon's top face around midspan at the deflection w_fail, over a gauge about the crack
    spacing: the difference of the mean displacement along the span of the face nodes at both ends of the gauge, over their
    distance [derived here]. A corner value of an element would hold the singularity under the load line, and a Gauss point lies
    inside the element, on a coarse mesh far below the face."""
    Z = np.load(npz); X = Z["nodes"].astype(float)
    i = int(np.argmin(np.abs(np.asarray(w_all) - w_fail))); u = Z["u"][i].astype(float).reshape(-1, 3)[:, 0]
    top = np.isclose(X[:, 2], X[:, 2].max()); tol = max(0.5 * float(np.median(np.abs(np.diff(np.unique(np.round(X[top, 0], 3)))))), 4.0)
    p, q = top & (np.abs(X[:, 0] - gauge / 2) < tol), top & (np.abs(X[:, 0] + gauge / 2) < tol)
    return float(-(u[p].mean() - u[q].mean()) / (X[p, 0].mean() - X[q, 0].mean()))


def row(f, l_e, mean, w_fail=None):
    """A row of the bending coupon from its run."""
    f = Path(f); R = json.load(open(f)); w, F = np.r_[0.0, R["w_mm"]], np.r_[0.0, R["F_N"]]; rr = np.asarray(R.get("relres", []), float)
    out = dict(l_e=float(l_e), elements=R.get("n_tets"), F10=float(np.interp(10, w, F)), F40=float(np.interp(40, w, F)), bad=int((rr > 0.0501).sum()), steps=len(rr), dt_s=R.get("dt_s"), w=w.tolist(), F=F.tolist())
    if mean is not None:
        g, Fb = mean; k = g <= w[-1]
        out["misfit"] = float(np.sqrt(np.mean((np.interp(g[k], w, F) - Fb[k]) ** 2)) / Fb.max())
    z = f.with_name(f.stem + "_snapshots.npz")
    if w_fail is not None and z.exists():
        out["eps_face"] = face_strain(z, R["w_mm"], w_fail)
    return out


def row_module(f, l_e, mean):
    """A row of the module from its light run."""
    R = json.load(open(f)); C = R["curve"]; w, F = np.r_[0.0, C["w"]], np.r_[0.0, C["F"]]; rr = np.asarray(C["resid"], float)
    out = dict(l_e=float(l_e), elements=R.get("tets"), K0=float(F[1] / w[1]) if w[1] > 0 else None, F_max=float(F.max()), w_at=float(w[int(np.argmax(F))]), bad=int((rr > 0.0501).sum()), steps=len(rr), dt_s=R.get("seconds"), w=w.tolist(), F=F.tolist(), eps_c=max(C.get("eps_c") or [0.0]))
    if mean is not None:
        g, Fb = mean; k = g <= w[-1]
        out["misfit"] = float(np.sqrt(np.mean((np.interp(g[k], w, F) - Fb[k]) ** 2)) / Fb.max())
    return out


def tested_runs():
    """The mesh test of 30 Oct 2026 in outputs/convergence_study/, the four materials of the grid's sets."""
    sys.path.insert(0, str(OUT))
    import convergence_study as cv
    return [(dict(m), {l: cv.path(m, l) for l in cv.L_E}) for m in cv.tested()]


def stored(folder):
    """The stored test as the result of a job, for the WB2.0 coupon; None for another coupon."""
    folder = Path(folder); P = pj.load(folder); B = P["specimens"]["bending"]
    if (float(B["span"]), float(B["b"]), float(B["h"]), float(P["concrete"]["E"])) != (500.0, 100.0, 15.0, 33500.0):
        return None
    a = pj.scan(folder, P)["bending"].get("mean")
    if not a:
        return None
    mean = (np.asarray(a["x"]), np.asarray(a["F"])); studies = []
    for m, files in tested_runs():
        if all(f.exists() for f in files.values()):
            rows = [row(f, l, mean) for l, f in sorted(files.items(), reverse=True)]
            w0, F0 = np.asarray(rows[-1]["w"]), np.asarray(rows[-1]["F"])
            for r in rows:
                g = np.linspace(0.0, min(r["w"][-1], w0[-1]), 200)
                r["change"] = float(np.sqrt(np.mean((np.interp(g, r["w"], r["F"]) - np.interp(g, w0, F0)) ** 2)) / F0.max())
            studies.append(dict(label="%s · %s set of 30 Oct 2026, f_t %.2f, G_F %.2f, E_r %.0f" % (pj.LAW_NAMES[m["law"]], m["set"], m["f_t"], m["G_F"], m["E_r"] / 1e3), law=m["law"], stored=True, rows=rows, material=dict(m)))
    return dict(kind="mesh", target="coupons", stored=True, mean=dict(x=a["x"], F=a["F"]), current=float(P["calibration"]["fe"]["mesh"]), converged=30.0, tol=0.02, studies=studies, dt_s=sum(r.get("dt_s") or 0 for s in studies for r in s["rows"])) if studies else None
