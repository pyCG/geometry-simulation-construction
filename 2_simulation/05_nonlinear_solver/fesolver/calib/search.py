"""The trust-region search on the linearised misfits [Conn et al. 2000; the minimax of the linear model as in Madsen 1975],
for any model the calibration runs; docs/calibration_c2_m7.tex Sec. 5.

At the iterate x the residual vectors of the coupons and their forward differences at x + a_k e_k give the linear model
r_C(x + d) = r_C + J_C d. The step minimises the model's largest misfit over the lattice of the rounding inside the trust
region |d_k| <= Delta a_k. It is taken when the true largest misfit falls. The region halves when the model predicted the
fall badly (eta < 0.25) and doubles when it predicted it well and the step reached its edge (eta > 0.75). The search ends
when no lattice step lowers the model, or when the region is smaller than the lattice.

search(evaluate, x0, free, ...): ``evaluate(points)`` gives for each point (a dict of the parameters) a dict {name: residual
vector}, or None when the point is out of reach, all points of a call in parallel."""
from __future__ import annotations

import numpy as np

KEYS = ("f_t", "G_F", "E_r")
LATTICE = dict(f_t=0.05, G_F=0.01, E_r=1000.0)                  # the rounding of a material
STEP = dict(f_t=0.25, G_F=0.05, E_r=5000.0)                     # the forward-difference steps a_k


def snap(x, free, bounds):
    """The free parameters on the lattice, inside the bounds; the held ones as they are."""
    return {k: float(np.clip(round(round(x[k] / LATTICE[k]) * LATTICE[k], 2), *bounds[k])) if k in free else float(x[k]) for k in KEYS}


def key(x):
    return (round(x["f_t"], 2), round(x["G_F"], 2), float(round(x["E_r"])))


def neighbours(x, free, bounds):
    """The forward-difference points of x, backward where the step leaves the bounds."""
    ys = []
    for k in free:
        y = dict(x); y[k] = x[k] + STEP[k] if x[k] + STEP[k] <= bounds[k][1] else x[k] - STEP[k]
        ys.append(snap(y, free, bounds))
    return ys


def largest(res):
    return max(float(np.linalg.norm(v)) for v in res.values())


def search(evaluate, x0, free, bounds, delta=4.0, max_iter=15, log=print, on_iter=None):
    """The minimum of the largest misfit from x0; returns (x, residuals at x, history, number of evaluated points)."""
    cache = {}
    n_points = [0]

    def ev(points):
        new = [y for y in points if key(y) not in cache]
        if new:
            for y, r in zip(new, evaluate(new)):
                cache[key(y)] = r; n_points[0] += 1
        return [cache[key(y)] for y in points]
    x = snap(x0, free, bounds)
    res0, *_ = ev([x] + neighbours(x, free, bounds))
    if res0 is None:
        raise ValueError("the start %s is out of reach" % (key(x),))
    hist = []
    for it in range(max_iter):
        m0 = largest(res0)
        ys = neighbours(x, free, bounds)
        nb = ev(ys)
        hist.append(dict(it=it, x=key(x), m=m0, misfits={c: float(np.linalg.norm(v)) for c, v in res0.items()}, delta=delta))
        log("it %d: f_t %.2f, G_F %.2f, E_r %.0f, largest misfit %.2f %%, region %.2f" % ((it,) + key(x) + (100 * m0, delta)))
        if on_iter:
            on_iter(it, x, m0)
        ok = [k for k, r in zip(free, nb) if r is not None]
        if not ok:
            break
        J = {c: np.stack([(r[c] - res0[c]) / ((y[k] - x[k]) / STEP[k]) for k, y, r in zip(free, ys, nb) if r is not None], axis=1) for c in res0}
        axes = []
        for k in ok:
            n = int(np.floor(delta * STEP[k] / LATTICE[k] + 1e-9))
            v = x[k] + LATTICE[k] * np.arange(-n, n + 1)
            v = v[(v >= bounds[k][0] - 1e-9) & (v <= bounds[k][1] + 1e-9)]
            axes.append((v - x[k]) / STEP[k])
        D = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")], axis=1)
        model = np.max([np.linalg.norm(res0[c][None, :] + D @ J[c].T, axis=1) for c in res0], axis=0)
        i = int(np.argmin(model + 1e-12 * np.abs(D).sum(axis=1)))        # ties: the shortest step
        d = D[i]
        if np.allclose(d, 0.0) or model[i] >= m0:
            log("  no lattice step inside the region lowers the model: converged")
            break
        y = snap(dict(x, **{k: x[k] + v * STEP[k] for k, v in zip(ok, d)}), free, bounds)
        ry, *_ = ev([y] + neighbours(y, free, bounds))
        if ry is None:
            delta = 0.5 * np.abs(d).max()
            log("  step to %s out of reach, region %.2f" % (key(y), delta))
            if delta * max(STEP[k] / LATTICE[k] for k in ok) < 1.0:
                break
            continue
        my = largest(ry)
        eta = (m0 - my) / (m0 - model[i])
        edge = np.abs(d).max() >= delta - min(LATTICE[k] / STEP[k] for k in ok)
        log("  step to f_t %.2f, G_F %.2f, E_r %.0f: model %.2f %%, true %.2f %%, eta %.2f" % (key(y) + (100 * model[i], 100 * my, eta)))
        if my < m0:
            x, res0 = y, ry
        if eta < 0.25:
            delta = 0.5 * np.abs(d).max()
        elif eta > 0.75 and edge:
            delta = min(2.0 * delta, 16.0)
        if delta * max(STEP[k] / LATTICE[k] for k in ok) < 1.0:
            log("  region smaller than the lattice: converged")
            break
    return x, res0, hist, n_points[0]
