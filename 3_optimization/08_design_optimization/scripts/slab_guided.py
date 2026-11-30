"""slab_guided - the guided search of the waterbomb slab: the parameters are steered towards m_Ed instead of searched at random.

    1. unit counts n_x, n_y from the largest module L^M and the least units;
    2. for a geometry (L_z, e_x) on the plate h = h_min and its least reinforcement that carries m_Ed: s_F tuned per module (slab_capacity.evaluate), then the fewest
       extra layers n_E in the strip, on the s_F of their module with the thickening e_h that holds them, then a larger roving area A_f; s_W = S_MAX;
    3. every grid from the least counts up to the largest grid nx_max x ny_max is screened on a coarse set of geometries, every grid is then refined by a
       pattern search on (L_z, e_x) towards the least kg CO2-eq/m2. h stays h_min: the depth L_z and the strip e_x find a geometry that can be
       built, e_y widens where the shape rule b/a <= 5 needs it, h_t thickens the steep facets for casting and e_h the strip for its layers (user, 2026-11-10: "minimize h, if you need more space for
       the reinforcement in the bottom, you add e_h"). Only a grid with no buildable geometry at h_min takes the next h on 5 mm.

Every design evaluated goes into the archive of the floor, as the full search does, so that the page reads it.

    python scripts/slab_guided.py     with the inputs of input/slab_inputs.yaml, or of SLAB_FLOOR in a search from the page
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import slab_capacity as sc  # noqa: E402
import slab_pareto as sp  # noqa: E402

A_FS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)     # roving area factors, tried in this order once n_E is at its largest
STEPS0 = dict(L_z=40.0, h=10.0, e_x=40.0)       # first steps of the pattern search, halved down to the grid of the variables
GRID = dict(L_z=5.0, h=5.0, e_x=5.0)
MAX_ROUNDS = 12
# every grid is refined, so each grid n_x x n_y has its own best design to choose (user, 2026-11-07)


def design(L_z, h, e_x, n_x, n_y, n_E, A_f, e_y=None):
    """The design vector on the grid, None when the finder refuses it; e_h the least that holds the layers of the strip, e_y at least max(20, 2h)."""
    e_h = sc.E_H_MIN
    if n_E:
        e_h = max(sc.E_H_MIN, math.ceil((sc.t_cast_strip(n_E, A_f, h) - h) / 5.0 - 1e-9) * 5.0)
        if e_h > sc.E_H_MAX:
            return None
    v = dict(L_x=sc.LX, L_y=sc.L, L_z=L_z, h=h, e_h=e_h, e_x=e_x, n_x=n_x, n_y=n_y, n_E=n_E, A_f=A_f, s_W=sc.S_MAX)
    return sp.decode(sp.encode(v), e_y)


def buildable(r):
    return r is not None and max(sp.closed_rules(r, sp.closed_form(r))) <= 0.0


H_STEP = 5.0
E_Y_STEP = 5.0


def least_ey(L_z, h, e_x, n_x, n_y):
    """The least e_y >= max(20, 2h) on 5 mm that makes the geometry buildable, None if none does: the top flange along y widens, the plate
    stays thin. A wider e_y shortens b against a, which the shape rule b/a <= 5 asks of a shallow module on a short floor (user, 2026-11-10)."""
    e0 = max(20.0, 2.0 * h)
    for e_y in np.arange(e0, sc.L / n_y / 4.0 + 1e-9, E_Y_STEP):
        if buildable(design(L_z, h, e_x, n_x, n_y, 0, 1.0, float(e_y))):
            return float(e_y)
    return None


def least_reinforcement(geom):
    """One geometry (L_z, e_x) on the plate h of its grid and its least reinforcement. h is never raised here, neither for capacity nor to make a
    geometry legal (a thicker plate bought the shape rule b/a <= 5 at h 35 on a 3 x 3 m floor, user 2026-11-10); M_R comes from the depth L_z
    (user, 2026-11-07: h as thin as possible, only the strip thickened by e_h, better a deeper module than a thicker plate).
    geom = (L_z, h, e_x, n_x, n_y). Returns (gwp, row, rows evaluated); gwp inf when the geometry cannot be built at h or does not carry m_Ed."""
    L_z, h, e_x, n_x, n_y = geom
    e_y = least_ey(L_z, float(h), e_x, n_x, n_y)
    if e_y is None:
        return math.inf, None, []
    return _least_at((L_z, float(h), e_x, n_x, n_y, e_y))


def _least_at(geom):
    """The least reinforcement of one geometry with its h and e_y that carries m_Ed at every module: the fewest extra layers by bisection, then a larger A_f."""
    L_z, h, e_x, n_x, n_y, e_y = geom
    rows = []

    def ok(n_E, A_f):
        r = design(L_z, h, e_x, n_x, n_y, n_E, A_f, e_y)
        if not buildable(r):
            return None
        q = sc.evaluate(r)
        rows.append(q)
        return q if q.get("status") == "ok" and q["M_R"] >= sc.m_required(q["L_y"]) - 1e-9 and math.isfinite(q["w"]) else False

    for a_f in A_FS:
        top = ok(12, a_f)
        if top is None:                                # the strip cannot hold 12 layers: find the most it holds
            n_hi = max((n for n in range(12, -1, -1) if buildable(design(L_z, h, e_x, n_x, n_y, n, a_f, e_y))), default=-1)
            if n_hi < 0:
                continue
            top = ok(n_hi, a_f)
        else:
            n_hi = 12
        if not top:
            continue
        lo, hi, best = -1, n_hi, top                   # ok(hi) holds, ok(lo) does not
        while hi - lo > 1:
            mid = (lo + hi) // 2
            q = ok(mid, a_f)
            if q:
                hi, best = mid, q
            else:
                lo = mid
        return best["gwp"], best, rows
    return math.inf, None, rows


def unit_counts():
    return sc.unit_counts()


def coarse(n_x, n_y, n_lz=4, n_ex=3):
    """A coarse set of geometries spread over the buildable region of the grid at the plate h of the grid: the depths L_z on 10 mm and the
    strips e_x on 10 mm that meet the closed-form rules, then n_lz depths across the buildable ones and n_ex strips across the buildable e_x
    of each depth. h is h_min, the next h on 5 mm only when no geometry of the grid can be built at h_min."""
    unit = sc.LX / n_x
    pick = lambda v, k: [v[round(j * (len(v) - 1) / max(1, k - 1))] for j in range(k)] if len(v) > k else list(v)  # noqa: E731
    for h in np.arange(sc.H_MIN, sc.H_MAX + 1e-9, H_STEP):
        region = {}
        for L_z in np.arange(sc.LZ_MIN, min(sc.LZ_MAX, sc.LM_MAX[2] - 2.0 * h) + 1e-9, 10.0):
            ex = [float(e) for e in np.arange(sc.EX_MIN, min(unit / 2.0, sc.EX_MAX + 1e-9), 10.0) if least_ey(float(L_z), float(h), float(e), n_x, n_y) is not None]
            if ex:
                region[float(L_z)] = ex
        if region:
            return [(L_z, float(h), e_x) for L_z in pick(sorted(region), n_lz) for e_x in sorted(set(pick(region[L_z], n_ex + 1)[1:]))]   # the narrowest strip left out, it carries least
    return []


def _snap(v, k):
    return round(v / GRID[k]) * GRID[k]


def run(path=None, fresh=True, progress=None):
    """The guided search on the floor of the inputs: every grid screened on a coarse set of geometries, every grid refined by the
    pattern search; returns the summary that the page shows."""
    t0 = time.time()
    path = path or sc.family_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    archive = sp.Archive(path, fresh)
    pairs = unit_counts()
    total, done = len(pairs) * (1 + MAX_ROUNDS), 0               # the refinement is counted at its most
    n_mk, screened, best_all = 0, [], []

    def keep(results):
        nonlocal n_mk
        for _, _, rows in results:
            for q in rows:
                if sc._key(q) not in archive.rows:
                    archive.add(dict(q))
                    n_mk += 1
        archive.store()

    with mp.Pool(max(1, os.cpu_count() - 2)) as pool:
        for n_x, n_y in pairs:                          # 1. screening of every grid
            grid = coarse(n_x, n_y)
            res = pool.map(least_reinforcement, [(g[0], g[1], g[2], n_x, n_y) for g in grid]) if grid else []
            keep(res)
            if res:
                i0 = int(np.argmin([c[0] for c in res]))
                if math.isfinite(res[i0][0]):
                    screened.append((res[i0][0], n_x, n_y, grid[i0], res[i0]))
            done += 1
            if progress:
                progress(done, total)
        screened.sort(key=lambda t: t[0])
        chosen = list(screened)
        total = len(pairs) + len(chosen) * MAX_ROUNDS
        for f_start, n_x, n_y, g0, r0 in chosen:      # 2. pattern search on every grid
            x, f0, cache = dict(L_z=g0[0], e_x=g0[2]), r0, {(g0[0], g0[2]): r0}     # h is not searched: the plate of the grid, h_min
            steps = {k: STEPS0[k] for k in ("L_z", "e_x")}
            for _ in range(MAX_ROUNDS):
                cand = []
                for k in ("L_z", "e_x"):
                    for sgn in (1, -1):
                        y = dict(x)
                        y[k] = _snap(x[k] + sgn * steps[k], k)
                        p = (y["L_z"], y["e_x"])
                        if not sc.LZ_MIN <= y["L_z"] <= sc.LZ_MAX or not sc.EX_MIN <= y["e_x"] <= sc.EX_MAX or y["L_z"] + 2.0 * g0[1] > sc.LM_MAX[2] or p in cache:
                            continue
                        cand.append(p)
                res = pool.map(least_reinforcement, [(p[0], g0[1], p[1], n_x, n_y) for p in cand]) if cand else []
                cache.update(zip(cand, res))
                keep(res)
                i = int(np.argmin([c[0] for c in res])) if res else -1
                if res and res[i][0] < f0[0] - 1e-9:
                    x, f0 = dict(L_z=cand[i][0], e_x=cand[i][1]), res[i]
                elif all(steps[k] <= GRID[k] for k in steps):
                    break
                else:
                    steps = {k: max(GRID[k], steps[k] / 2.0) for k in steps}
                done += 1
                if progress:
                    progress(done, total)
            best_all.append(dict(n_x=n_x, n_y=n_y, gwp=f0[0], L_z=x["L_z"], h=float(f0[1]["h"]), e_y=float(f0[1]["e_y"]), e_x=x["e_x"], n_E=int(f0[1]["n_E"]), A_f=float(f0[1]["A_f"])))
    s = int(time.time() - t0)
    info = dict(method="guided", material=sc.wb_material(), grids=[list(p) for p in pairs], n_mk=n_mk, seconds=s, pairs=len(pairs), screened=[dict(n_x=t[1], n_y=t[2], gwp=t[0]) for t in screened], best=sorted(best_all, key=lambda b: b["gwp"]))
    with open(path[:-4] + "_search.json", "w") as fh:
        json.dump(info, fh)
    print(f"guided search, {len(pairs)} grids screened, {len(chosen)} refined, {n_mk} M-k designs, time {s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s", flush=True)
    return info


if __name__ == "__main__":
    out = sc.family_path()

    def progress(k, n):
        with open(out + ".progress", "w") as fh:
            fh.write(f"{k} {n}")

    run(progress=progress)
    if os.path.exists(out + ".progress"):
        os.remove(out + ".progress")
