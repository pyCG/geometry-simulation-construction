"""
mechanism - capacity of a folded module from mechanisms of its facet plates: kinematic upper bounds, the cracking of the creases, the strips

The plates are those of facet_beam (every facet plate of a solid, cut by the planes y = const). The mechanism has two hinges at y = +-y_h
across the span 2a (supports at y = +-a, the load F at y = 0): the block |y| < y_h moves down by delta, each outer part turns by
theta = delta / (a - y_h), and every plate p of an outer part turns about its own axis, the line y = y_h, z = z0_p parallel to x:

    u_y = theta (z0_p - z),   u_z = theta (y - y_h) - delta                                                               (1)

All plates share the deflection; two plates p, q of one solid slide on each other at their crease by the same amount everywhere,

    du = u_p - u_q = theta (z0_p - z0_q) e_y,   opening du . m = theta (z0_p - z0_q) m_y,   m the interface normal into p   (2)

Work of the load = dissipation, both outer parts:

    F delta = 2 theta [ sum_p h_p(z0_p) + sum_pq D_pq |z0_p - z0_q| ]   ->   F = 2 / (a - y_h) min_z0 [ ... ]                    (3)

h_p(z0) the dissipation of plate p in the hinge per unit rotation: rigid-plastic, concrete crushing above the axis at f_c, rovings in
tension below it at f_ru (their y-share c), no concrete tension:

    h_p(z0) = f_c sum_cells a (z - z0)^+ + f_ru sum_rovings A c (z0 - z_r)^+                                               (4)

convex and piecewise linear in z0, so (3) is a linear programme (HiGHS). The crease term D_pq per unit relative axis height:
    "coulomb"  concrete as a modified Coulomb material with f_t = 0 [Nielsen and Hoang 2016, Sec. 3.3]: a crease can move only when
               the displacement makes the angle alpha >= phi with it, sin(alpha) = sign(z0_p - z0_q) m_y, and then dissipates
               1/2 f_c (1 - sin alpha) per unit area and displacement, plus the weft rovings that cross it at f_ru; otherwise it is locked
    "slide"    a cracked crease that slides at the strength tau_R on its tangential slip, opening free: D = tau_R sum L_c dy.

Besides the bounds: the elastic composite section at every y (rovings transformed with E_r / E_c), the shear flow of the open section at
each crease q = V S / I and the load at which the principal stress there reaches f_t (crease cracking); and the strips: every plate a beam
on its own (no shear across the creases), its moment resistance M_R,p from the strain-compatible M-k of moment_curvature, F = 2 sum M_R,p / (a - y_h).
"""
import math
import pickle
import time
from pathlib import Path

import numpy as np

from . import bolted_beam as bb
from . import facet_beam as fb
from . import moment_curvature as mk

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "outputs" / "analytical" / "cache"
VERSION = 1
SIN_PHI = 0.6               # tan phi = 0.75, phi = 36.9 deg [Nielsen and Hoang 2016]
L_MIN = 5.0                 # mm: a contact of plates shorter than this in a cut is a touching corner of the raster, not a crease


# ------------------------------------------------------------------------------------------------------------------ cuts
def cut(B, y, cell=2.5, with_cells=False):
    """The plates of the facet model B in the plane y: {member: x, z, a of the cells, xr, zr, ar (A c), cr of the warp rovings} and the
    interfaces of two plates of one body {(p, q): (L_c, x_mid, z_mid)}; the assignment of the cells is that of FacetBeam._sections.
    with_cells: also the cells of every body {body: [(ix, iz, member), ...]} (for the contacts of the pieces of an assembly)."""
    mem = B.asm["members"]
    out, grid = {}, {}
    keys = ("x", "z", "a", "xr", "zr", "ar", "cr")
    for sid, sol in B.by.items():
        X = sol["X"]
        if not (X[:, 1].min() < y < X[:, 1].max()):
            continue
        r = fb.raster(sol, y, cell, B.m["A_warp"])
        if r is None:
            continue
        ks = [k for k in B.plates[sid] if mem[k]["P"] is not None and mem[k]["y0"] < y < mem[k]["y1"]]
        segs = [(k, fb.segment_at(mem[k]["P"], y)) for k in ks]
        segs = [(k, s) for k, s in segs if s is not None and abs(mem[k]["n"][1]) < 0.95]
        if segs:
            ids = np.array([k for k, _ in segs])
            own = ids[np.argmin(np.vstack([fb._dist_seg(r["x"], r["z"], s) for _, s in segs]), axis=0)]
            own_r = ids[np.argmin(np.vstack([fb._dist_seg(r["xr"], r["zr"], s) for _, s in segs]), axis=0)] if len(r["xr"]) else np.zeros(0, int)
        else:
            own = np.full(len(r["x"]), B.plates[sid][0])
            own_r = np.full(len(r["xr"]), B.plates[sid][0])
        for k in np.unique(own):
            s = own == k
            o = out.setdefault(int(k), {q: [] for q in keys})
            o["x"].append(r["x"][s]); o["z"].append(r["z"][s]); o["a"].append(r["a"][s])
        for k in np.unique(own_r):
            s = own_r == k
            o = out.setdefault(int(k), {q: [] for q in keys})
            o["xr"].append(r["xr"][s]); o["zr"].append(r["zr"][s]); o["ar"].append(r["ar"][s]); o["cr"].append(r["cr"][s])
        grid.setdefault(B.body_of.get(sid, sid), []).append((r["ix"], r["iz"], own))
    for o in out.values():
        for q in keys:
            o[q] = np.concatenate(o[q]) if o[q] else np.zeros(0)
    inter = {}
    for parts in grid.values():
        IX = np.concatenate([q[0] for q in parts]); IZ = np.concatenate([q[1] for q in parts]); OWN = np.concatenate([q[2] for q in parts])
        key = IX.astype(np.int64) * 100003 + IZ
        order = np.argsort(key); ks = key[order]
        for dx, dz in ((1, 0), (0, 1)):
            nb = (IX + dx).astype(np.int64) * 100003 + (IZ + dz)
            j = np.searchsorted(ks, nb)
            ok = (j < len(ks)) & (ks[np.minimum(j, len(ks) - 1)] == nb)
            a_i = np.flatnonzero(ok); b_i = order[j[ok]]
            d = OWN[a_i] != OWN[b_i]
            a_i, b_i = a_i[d], b_i[d]
            for p, q, xa, za in zip(np.minimum(OWN[a_i], OWN[b_i]), np.maximum(OWN[a_i], OWN[b_i]), IX[a_i], IZ[a_i]):
                L, sx, sz = inter.get((int(p), int(q)), (0.0, 0.0, 0.0))
                inter[(int(p), int(q))] = (L + cell, sx + (xa + 0.5 * dx + 0.5) * cell * cell, sz + (za + 0.5 * dz + 0.5) * cell * cell)
    inter = {k: (L, sx / L, sz / L) for k, (L, sx, sz) in inter.items() if L >= L_MIN}
    if with_cells:
        return out, inter, grid
    return out, inter


def interface_normal(B, out, pq, xm, zm, y):
    """The normal m of the interface of the plates p, q (pointing into p): for a fold the bisector of the plates, m = (e_p - e_q) / |..|, e
    the direction in a plate across the crease line d = n_p x n_q, away from it; for two plates in one plane the in-plane direction from q to p."""
    mem = B.asm["members"]
    p, q = pq
    n_p, n_q = np.asarray(mem[p]["n"], float), np.asarray(mem[q]["n"], float)
    cen = {k: np.array([np.average(out[k]["x"], weights=out[k]["a"]), y, np.average(out[k]["z"], weights=out[k]["a"])]) for k in pq}
    d = np.cross(n_p, n_q)
    if np.linalg.norm(d) < 1e-6:
        v = cen[p] - cen[q]
        v -= (v @ n_p) * n_p
        v[1] = 0.0
        return v / np.linalg.norm(v)
    d /= np.linalg.norm(d)
    c = np.array([xm, y, zm])

    def e(k, n):
        v = np.cross(d, n)
        v /= np.linalg.norm(v)
        return v if (cen[k] - c) @ v > 0 else -v
    m = e(p, n_p) - e(q, n_q)
    return m / np.linalg.norm(m)


def span(B):
    """a: the distance of the supports from the load at y = 0, and the end of the plates."""
    ys = sorted(abs(y) for y, _ in B.asm["supports"])
    return float(ys[0]), float(B.asm["y_max"])


def creases(B, y_from, dy=5.0):
    """The creases of the outer part y > y_from: {(p, q): dict(A=sum L_c dy, m=mean normal, A_true=area of the interface)}."""
    _, y_end = span(B)
    acc = {}
    for y in np.arange(y_from + 0.5 * dy, y_end, dy):
        o, it = cut(B, y)
        for pq, (L, xm, zm) in it.items():
            m = interface_normal(B, o, pq, xm, zm, y)
            r = acc.setdefault(pq, dict(A=0.0, m=np.zeros(3), A_true=0.0))
            r["A"] += L * dy
            r["m"] += L * dy * m
            r["A_true"] += L * dy / max(math.sqrt(max(1.0 - m[1] ** 2, 0.0)), 1e-3)
    for r in acc.values():
        r["m"] = r["m"] / np.linalg.norm(r["m"])
    return acc


# ------------------------------------------------------------------------------------------------------------------ bounds
def hinge(o, zg, m):
    """(4) on the grid zg: h(z0) [N mm per unit rotation]."""
    return (m["f_c"] * (o["a"][None] * np.maximum(o["z"][None] - zg[:, None], 0.0)).sum(1)
            + m["f_ru"] * (o["ar"][None] * np.maximum(zg[:, None] - o["zr"][None], 0.0)).sum(1))


def bound(B, y_h, mode="coulomb", tau=0.0, cr=None, hinge_cut=None):
    """The least F of (3) for the hinges at +-y_h: mode "coulomb" (Nielsen, f_t = 0) or "slide" (cracked creases at tau_R = tau).
    Returns F [kN], the axes z0 of the plates, the slips of the creases and the plates."""
    from scipy.optimize import linprog
    a, _ = span(B)
    out, _ = hinge_cut if hinge_cut is not None else cut(B, y_h)
    mem = B.asm["members"]
    P = sorted(k for k in out if mem[k]["P"] is not None and mem[k]["y1"] > y_h + 1.0 and len(out[k]["a"]))
    cr = creases(B, y_h) if cr is None else cr
    idx = {p: i for i, p in enumerate(P)}
    n = len(P)
    pairs = [pq for pq in cr if pq[0] in idx and pq[1] in idx]
    nv = 2 * n + len(pairs)
    cost = np.zeros(nv)
    cost[n:2 * n] = 1.0
    zall = np.concatenate([np.r_[out[p]["z"], out[p]["zr"]] for p in P])
    zg = np.arange(zall.min() - 30.0, zall.max() + 30.0, 0.5)
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for p in P:                                                  # t_p >= h_p: the tangents of the convex h_p on the grid
        h = hinge(out[p], zg, B.m)
        s = np.gradient(h, zg)
        r = np.zeros((len(zg), nv)); r[:, idx[p]] = s; r[:, n + idx[p]] = -1.0
        A_ub.append(r); b_ub.append(s * zg - h)
    locked = []
    for j, pq in enumerate(pairs):
        p, q = pq
        r = np.zeros(nv); r[idx[p]] = 1.0; r[idx[q]] = -1.0
        if mode == "coulomb":
            my = float(cr[pq]["m"][1])
            if abs(my) < SIN_PHI:                                # alpha < phi both ways: no displacement of the crease
                A_eq.append(r); b_eq.append(0.0); locked.append(pq)
                continue
            A_ub.append(-np.sign(my) * r[None]); b_ub.append(np.zeros(1))   # only the opening sense is admissible
            weft = B.reinf["n_layers"] * B.reinf["A_weft"] / B.reinf["l_y"] * B.m["f_ru"] * abs(my) * cr[pq]["A_true"] / B.reinf["t"]
            cost[2 * n + j] = 0.5 * B.m["f_c"] * (1.0 - abs(my)) * cr[pq]["A_true"] + weft
        else:
            cost[2 * n + j] = tau * cr[pq]["A"]
        for sg in (1.0, -1.0):                                   # s_pq >= |z0_p - z0_q|
            rr = sg * r.copy(); rr[2 * n + j] = -1.0
            A_ub.append(rr[None]); b_ub.append(np.zeros(1))
    sol = linprog(cost, A_ub=np.vstack(A_ub), b_ub=np.concatenate(b_ub), A_eq=np.array(A_eq) if A_eq else None,
                  b_eq=np.array(b_eq) if b_eq else None, bounds=[(zg[0], zg[-1])] * n + [(None, None)] * n + [(0.0, None)] * len(pairs),
                  method="highs")
    if sol.status != 0:
        raise RuntimeError(f"mechanism LP at y_h {y_h}: {sol.message}")
    z0 = {p: float(sol.x[idx[p]]) for p in P}
    return dict(F=2.0 * sol.fun / (a - y_h) / 1e3, z0=z0, plates=P, locked=locked,
                slip={pq: abs(z0[pq[0]] - z0[pq[1]]) for pq in pairs}, hinge={p: float(sol.x[n + idx[p]]) for p in P})


# ------------------------------------------------------------------------------------------------------------------ elastic
def crease_cracking(B, ys):
    """At every y: the transformed composite section, centroid z_b, I; for each crease of the open section the load F at which the
    principal stress at the crease reaches f_t (sigma = M (z_b - z_c) / I, tau = V S / (I L_c), V = F / 2, M = V (a - y)), and the load of
    the first flexural crack (the lowest fibre at f_t). Rows (y, p, q, F_cr [kN], S, I, L_c) and {y: F_flex [kN]}."""
    a, _ = span(B)
    m = B.m
    n_r = m["E_r"] / m["E_c"]
    rows, flex = [], {}
    for y in ys:
        out, inter = cut(B, y)
        P = list(out)
        z = np.concatenate([out[k]["z"] for k in P] + [out[k]["zr"] for k in P])
        A = np.concatenate([out[k]["a"] for k in P] + [(n_r - 1.0) * out[k]["ar"] for k in P])
        own = np.concatenate([np.full(len(out[k]["z"]), k) for k in P] + [np.full(len(out[k]["zr"]), k) for k in P])
        zb = float((A * z).sum() / A.sum())
        I = float((A * (z - zb) ** 2).sum())
        zmin = min(out[k]["z"].min() for k in P if len(out[k]["z"]))
        flex[float(y)] = 2.0 * m["f_t"] * I / (zb - zmin) / (a - y) / 1e3
        edges = list(inter.items())
        for (p, q), (L, xm, zm) in edges:
            adj = {k: set() for k in P}
            for (pp, qq), _ in edges:
                if {pp, qq} != {p, q}:
                    adj[pp].add(qq); adj[qq].add(pp)
            side, stack = {p}, [p]
            while stack:
                for j in adj[stack.pop()]:
                    if j not in side:
                        side.add(j); stack.append(j)
            if q in side:                                        # a closed cell: the shear flow of an open section does not apply
                continue
            sel = np.isin(own, list(side))
            S = abs(float((A[sel] * (z[sel] - zb)).sum()))
            t1, s1 = 0.5 * S / (I * L), 0.5 * (a - y) * (zb - zm) / I    # per unit F
            den = 0.5 * s1 + math.sqrt(0.25 * s1 * s1 + t1 * t1)
            F = m["f_t"] / den if den > 0.0 else math.inf           # no shear and compression at the crease: it does not crack
            rows.append((float(y), p, q, F / 1e3, S, I, L))
    return rows, flex


def strip_section(o, m, dz=1.0):
    """A plate in the cut as a section of moment_curvature: layers dz of its cells, its warp rovings (A_warp, c)."""
    z0 = math.floor(o["z"].min()) - 1.0
    nb = int(math.ceil((o["z"].max() - z0) / dz)) + 2
    i = ((o["z"] - z0) / dz).astype(int)
    b = np.bincount(i, o["a"], minlength=nb) / dz
    zc = z0 + (np.arange(nb) + 0.5) * dz
    keep = b > 0
    return mk.Section(zc[keep], b[keep], dz, o["zr"], np.full(len(o["zr"]), m["A_warp"]), o["cr"], float(np.ptp(o["x"])) or 1.0)


def strips(B, y_h, hinge_cut=None):
    """Every plate of the cut at y_h on its own: M_R,p of its strain-compatible M-k and F = 2 sum M_R,p / (a - y_h) [kN]."""
    a, _ = span(B)
    out, _ = hinge_cut if hinge_cut is not None else cut(B, y_h)
    mem = B.asm["members"]
    MR = {}
    for p, o in out.items():
        if mem[p]["P"] is None or mem[p]["y1"] <= y_h + 1.0 or not len(o["a"]):
            continue
        S = strip_section(o, B.m)
        k_max = 4.0 * B.m["f_ru"] / B.m["E_r"] / max(float(np.ptp(S.z)), 5.0)
        MR[p] = S.moment_curvature(B.m, kappa_max=k_max)["M_R"] if len(o["zr"]) else 0.0
    return dict(F=2.0 * sum(MR.values()) / (a - y_h) / 1e3, M_R=MR)


# ------------------------------------------------------------------------------------------------------------------ runs
def wb10_module():
    """The facet model of the WB1.0 module test (facet_beam.wb10_module: TMS module and web bonded, the material of the FE runs)."""
    return fb.wb10_module(2)


def run_module(recalculate=False, y_hs=None, taus=None):
    """All mechanism results of the WB1.0 module, cached in outputs/analytical/cache: per hinge position the Coulomb bound, the bound with
    free creases and the strips; the bound against tau_R; the crease cracking along y; the section of the governing hinge."""
    path = CACHE / f"wb10_module_mechanism_v{VERSION}.pkl"
    if path.exists() and not recalculate:
        return pickle.loads(path.read_bytes())
    t0 = time.time()
    B = wb10_module()
    a, _ = span(B)
    y_hs = np.arange(8.0, 201.0, 8.0) if y_hs is None else np.asarray(y_hs, float)
    rho_w = B.reinf["n_layers"] * B.reinf["A_warp"] / (B.reinf["l_x"] * B.reinf["t"])
    rho_f = B.reinf["n_layers"] * B.reinf["A_weft"] / (B.reinf["l_y"] * B.reinf["t"])
    tau_marks = dict(f_t=B.m["f_t"], weft=rho_f * B.m["f_ru"], disc=math.sqrt(rho_w * rho_f) * B.m["f_ru"])
    taus = np.r_[np.linspace(0.0, 16.0, 33), sorted(tau_marks.values())] if taus is None else np.asarray(taus, float)
    taus = np.unique(np.round(taus, 4))
    per = []
    t_b, t_s = 0.0, 0.0
    for y_h in y_hs:
        hc = cut(B, y_h)
        cr = creases(B, y_h)
        t1 = time.time()
        co = bound(B, y_h, "coulomb", cr=cr, hinge_cut=hc)
        fr = bound(B, y_h, "slide", tau=0.0, cr=cr, hinge_cut=hc)
        sl = {float(t): bound(B, y_h, "slide", tau=t, cr=cr, hinge_cut=hc)["F"] for t in taus}
        t2 = time.time()
        st = strips(B, y_h, hinge_cut=hc)
        t3 = time.time()
        t_b += t2 - t1
        t_s += t3 - t2
        per.append(dict(y_h=float(y_h), coulomb=co, free=fr, slide=sl, strips=st, my={pq: float(r["m"][1]) for pq, r in cr.items()}))
    t_bound = time.time() - t0 - t_s
    t1 = time.time()
    ys = np.arange(12.5, a, 12.5)
    rows, flex = crease_cracking(B, ys)
    t_crack = time.time() - t1
    best = lambda key: min(per, key=lambda r: r[key]["F"])            # noqa: E731
    gov = best("strips")["y_h"]
    sec = cut(B, gov)[0]
    mem = B.asm["members"]
    out = dict(a=a, y_hs=y_hs, per=per, taus=taus, tau_marks=tau_marks, slide_min={float(t): min(r["slide"][float(t)] for r in per) for t in taus},
               coulomb=best("coulomb"), free=best("free"), strips=best("strips"), crease_rows=rows, flex=flex,
               crease_F=min(r[3] for r in rows), crease_at=min(rows, key=lambda r: r[3]), flex_F=min(flex.values()),
               section={p: dict(x=o["x"], z=o["z"], zr=o["zr"], xr=o["xr"]) for p, o in sec.items()}, gov=gov,
               names={k: mm["name"] for k, mm in enumerate(mem)}, material=dict(B.m), reinf=dict(B.reinf),
               seconds=dict(bounds=t_bound, strips=t_s, cracking=t_crack, total=time.time() - t0))
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def hms(sec):
    return bb.hms(sec)


# ------------------------------------------------------------------------------------------------------------------ assembly
# The pieces of an assembly are separate bodies: bolted to each other and resting on each other. One hinge with one rotation of the whole
# outer part cannot describe the lap joints, so the half span s = y - y_L >= 0 (y_L the load) is cut by planes s_k into segments. In every
# segment k every piece b is a rigid block in the plane y-z, a rotation w_bk about x and a vertical translation v_bk, and every plate p of
# it has its own translation along y:
#
#     u_y = v_y,pk - w_bk z,   u_z = v_bk + w_bk s                                                                         (5)
#
# A plate that crosses a plane s_k is a hinge there. Its opening at the height z is the jump of u_y,
#
#     Delta(z) = (v_y,pk - v_y,p(k-1)) - (w_bk - w_b(k-1)) z,                                                              (6)
#
# dissipating as (4): f_c a max(-Delta, 0) per concrete cell, f_ru A c max(Delta, 0) per roving. u_z of a piece is continuous at a plane
# (no sliding across a hinge). The segment at the load holds both halves: by symmetry v_y = 0 for the plates crossing s = 0, w = 0, and
# the loaded pieces move down by delta = 1. Creases of a piece within a segment as in the module. Bolts: rigid-plastic, V_R for any
# direction of the relative displacement of their two plates (assumed). Contact of two pieces: no penetration, no friction,
# m . (u_p - u_q) >= 0 with m the normal into p. Supports: u_z = 0 at s = a. Work of one half: F/2 * 1 = D  ->  F = 2 min D.

N_DIR = 16                  # directions of the polygon that bounds |Delta u| of a bolt from above


class _LP:
    """A linear programme written row by row: variables by name, rows as {variable: coefficient}."""

    def __init__(self):
        self.index, self.cost, self.lo, self.hi = {}, [], [], []
        self.ub, self.eq = [], []

    def var(self, key, lo=None, hi=None, cost=0.0):
        if key in self.index:
            return self.index[key]
        self.index[key] = len(self.cost)
        self.cost.append(cost)
        self.lo.append(lo)
        self.hi.append(hi)
        return self.index[key]

    def le(self, row, rhs=0.0):                                   # sum c x <= rhs
        self.ub.append((row, rhs))

    def equal(self, row, rhs=0.0):
        self.eq.append((row, rhs))

    def _matrix(self, rows):
        from scipy.sparse import csr_matrix
        r, c, v = [], [], []
        for i, (row, _) in enumerate(rows):
            for j, coef in row.items():
                r.append(i)
                c.append(j)
                v.append(coef)
        return csr_matrix((v, (r, c)), shape=(len(rows), len(self.cost))), np.array([rhs for _, rhs in rows])

    def solve(self):
        from scipy.optimize import linprog
        A_ub, b_ub = self._matrix(self.ub)
        A_eq, b_eq = self._matrix(self.eq) if self.eq else (None, None)
        return linprog(np.array(self.cost), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=list(zip(self.lo, self.hi)), method="highs")


def _add(row, terms, factor=1.0):
    """row += factor * terms (both {variable: coefficient})."""
    for j, c in terms.items():
        row[j] = row.get(j, 0.0) + factor * c
    return row


def assembly_planes(B, y_L, a, step=25.0, first=8.0):
    """The hinge planes s_k: 0, first, then every step up to the support, none inside a web that lies across the span (normal to y)."""
    webs = []
    for sid, k_list in B.plates.items():
        if all(B.asm["members"][k]["P"] is None for k in k_list):
            Y = B.by[sid]["X"][:, 1] - y_L
            webs.append((float(Y.min()) - 1.0, float(Y.max()) + 1.0))
    planes = [0.0, float(first)]
    s = step
    while s < a - 1e-6:
        inside = False
        for lo, hi in webs:
            if lo <= s <= hi:
                inside = True
        if s > first and not inside:
            planes.append(float(s))
        s += step
    return planes


def segment(planes, s):
    """The segment k of the half span that holds s: planes[k] <= s < planes[k + 1]."""
    import bisect
    return max(bisect.bisect_right(planes, s) - 1, 0)


def _normal_contact(B, p, q, dx, dz):
    """The contact normal m into p of the plates p (one piece) and q (another piece): the plate normal when the plates lie on each other
    (parallel), else the mean direction from the cells of q to those of p in the cut; dx, dz the mean of x_p - x_q, z_p - z_q."""
    mem = B.asm["members"]
    n_p, n_q = mem[p]["n"], mem[q]["n"]
    if n_p is not None and n_q is not None:
        n_p = np.asarray(n_p, float)
        n_q = np.asarray(n_q, float)
        if abs(n_p @ n_q) > 0.8 and math.hypot(n_p[0], n_p[2]) > 0.2:
            if n_p[0] * dx + n_p[2] * dz < 0.0:
                n_p = -n_p
            return n_p
    d = math.hypot(dx, dz)
    return np.array([dx / d, 0.0, dz / d]) if d > 0.0 else np.array([0.0, 0.0, 1.0])


def assembly_data(B, planes, y_L, ds=5.0, reach=1.5):
    """Everything the LP of the assembly reads from the geometry, for the half s >= 0:
    the cuts at the planes; per segment the creases of every piece {(k, p, q): dict(A, m, A_true, lock)} and the contacts of two pieces
    {(k, p, q): dict(m, s0, s1, z0, z1)}. Cells of two pieces closer than reach cells are in contact."""
    from scipy.spatial import cKDTree
    s_end = B.asm["y_max"] - y_L
    mem = B.asm["members"]
    hinge_cuts = {}
    for k in range(1, len(planes)):
        hinge_cuts[k] = cut(B, y_L + planes[k])[0]
    creases_k, contacts_k = {}, {}
    cell = 2.5
    s = 0.5 * ds
    while s < s_end:
        k = segment(planes, s)
        out, inter, grid = cut(B, y_L + s, with_cells=True)
        for (p, q), (L, xm, zm) in inter.items():                # creases of one piece
            r = creases_k.setdefault((k, p, q), dict(A=0.0, m=np.zeros(3), A_true=0.0, lock=False))
            if mem[p]["P"] is None or mem[q]["P"] is None:       # a web across the span is bonded to its plates
                r["lock"] = True
                continue
            m = interface_normal(B, out, (p, q), xm, zm, y_L + s)
            r["A"] += L * ds
            r["m"] += L * ds * m
            r["A_true"] += L * ds / max(math.sqrt(max(1.0 - m[1] ** 2, 0.0)), 1e-3)
        bodies = list(grid)
        cells = {}
        for b in bodies:
            ix = np.concatenate([g[0] for g in grid[b]])
            iz = np.concatenate([g[1] for g in grid[b]])
            own = np.concatenate([g[2] for g in grid[b]])
            cells[b] = (ix, iz, own)
        for i in range(len(bodies)):                             # contacts of two pieces
            for j in range(i + 1, len(bodies)):
                ix_a, iz_a, own_a = cells[bodies[i]]
                ix_b, iz_b, own_b = cells[bodies[j]]
                tree = cKDTree(np.column_stack([ix_b, iz_b]))
                hits = tree.query_ball_point(np.column_stack([ix_a, iz_a]), reach)
                for ia, js in enumerate(hits):
                    for jb in js:
                        p, q = int(own_a[ia]), int(own_b[jb])
                        if p > q:                                # the key is ordered, the normal points into the first
                            p, q = q, p
                            sign = -1.0
                        else:
                            sign = 1.0
                        r = contacts_k.setdefault((k, p, q), dict(dx=0.0, dz=0.0, n=0, s0=s, s1=s, z0=math.inf, z1=-math.inf))
                        r["dx"] += sign * (ix_a[ia] - ix_b[jb]) * cell
                        r["dz"] += sign * (iz_a[ia] - iz_b[jb]) * cell
                        r["n"] += 1
                        r["s0"] = min(r["s0"], s)
                        r["s1"] = max(r["s1"], s)
                        za, zb = (iz_a[ia] + 0.5) * cell, (iz_b[jb] + 0.5) * cell
                        r["z0"] = min(r["z0"], za, zb)
                        r["z1"] = max(r["z1"], za, zb)
        s += ds
    for r in creases_k.values():
        n = np.linalg.norm(r["m"])
        r["m"] = r["m"] / n if n > 0.0 else r["m"]
    for (k, p, q), r in contacts_k.items():
        r["m"] = _normal_contact(B, p, q, r["dx"] / r["n"], r["dz"] / r["n"])
    return dict(hinge_cuts=hinge_cuts, creases=creases_k, contacts=contacts_k, ds=ds)


def assembly_bound(B, data, planes, y_L, a, loaded, supported, mode="coulomb", tau=0.0, bolts=True, dz=2.5):
    """The least F [kN] over the mechanisms of segments (5) of the assembly B: the creases "coulomb" or "slide" (tau), the bolts at V_R
    (bolts=True) or failed (False). loaded, supported: the pieces under the load and on the supports. Returns F and the mechanism."""
    mem = B.asm["members"]
    m = B.m
    lp = _LP()
    n_seg = len(planes)
    s_end = B.asm["y_max"] - y_L

    def body(p):
        return B.body_of[mem[p]["solid"]]

    plate_segs = {}                                              # the segments every plate of the half s >= 0 lies in
    for p, mm in enumerate(mem):
        s0, s1 = mm["y0"] - y_L, mm["y1"] - y_L
        if s1 <= 0.0:
            continue
        ks = []
        for k in range(n_seg):
            lo = planes[k]
            hi = planes[k + 1] if k + 1 < n_seg else s_end + 1.0
            if s0 < hi and s1 > lo:
                ks.append(k)
        plate_segs[p] = ks
    body_segs = {}
    for p, ks in plate_segs.items():
        body_segs.setdefault(body(p), set()).update(ks)

    for b, ks in body_segs.items():                              # the variables of the blocks
        for k in ks:
            if k == 0 and b in loaded:
                lp.var(("w", b, k), 0.0, 0.0)
                lp.var(("v", b, k), -1.0, -1.0)
            else:
                lp.var(("w", b, k))
                lp.var(("v", b, k))
    for p, ks in plate_segs.items():
        for k in ks:
            if k == 0 and mem[p]["y0"] - y_L < 0.0:              # crosses the plane of symmetry
                lp.var(("vy", p, k), 0.0, 0.0)
            else:
                lp.var(("vy", p, k))

    def uy(p, k, z):
        return {lp.index[("vy", p, k)]: 1.0, lp.index[("w", body(p), k)]: -z}

    def uz(b, k, s):
        return {lp.index[("v", b, k)]: 1.0, lp.index[("w", b, k)]: s}

    def near(p, k):                                              # the segment of p nearest to k (a bolt at the end of a plate)
        ks = plate_segs[p]
        return min(ks, key=lambda j: abs(j - k))

    for b, ks in body_segs.items():                              # u_z of a piece is continuous at a plane
        for k in sorted(ks):
            if k - 1 in ks:
                row = _add({}, uz(b, k, planes[k]))
                _add(row, uz(b, k - 1, planes[k]), -1.0)
                lp.equal(row, 0.0)

    hinge_terms = []                                             # the hinges (6): one variable per bin of concrete and per roving bin
    for k in range(1, n_seg):
        out = data["hinge_cuts"][k]
        for p, o in out.items():
            if p not in plate_segs or k not in plate_segs[p] or k - 1 not in plate_segs[p] or not len(o["a"]):
                continue
            iz = np.floor(o["z"] / dz).astype(int)
            bins = {}
            for i in range(len(iz)):
                acc = bins.setdefault(int(iz[i]), [0.0, 0.0])
                acc[0] += o["a"][i]
                acc[1] += o["a"][i] * o["z"][i]
            terms = []
            for acc in bins.values():                            # concrete: f_c a max(-Delta, 0)
                terms.append((-m["f_c"] * acc[0], acc[1] / acc[0]))
            for i in range(len(o["zr"])):                        # rovings: f_ru A c max(Delta, 0)
                terms.append((m["f_ru"] * o["ar"][i], float(o["zr"][i])))
            for coef, z in terms:
                d = lp.var(("hinge", k, p, len(hinge_terms)), 0.0, None, 1.0)
                hinge_terms.append((k, p, d))
                delta = _add({}, uy(p, k, z))
                _add(delta, uy(p, k - 1, z), -1.0)
                row = _add({}, delta, coef)
                row[d] = row.get(d, 0.0) - 1.0
                lp.le(row, 0.0)

    crease_vars = []                                             # creases of a piece within a segment
    for (k, p, q), r in data["creases"].items():
        if p not in plate_segs or q not in plate_segs or k not in plate_segs[p] or k not in plate_segs[q]:
            continue
        dv = _add({}, {lp.index[("vy", p, k)]: 1.0})
        _add(dv, {lp.index[("vy", q, k)]: -1.0})
        if r["lock"]:
            lp.equal(dv, 0.0)
            continue
        if mode == "coulomb":
            my = float(r["m"][1])
            if abs(my) < SIN_PHI:
                lp.equal(dv, 0.0)
                continue
            lp.le(_add({}, dv, -math.copysign(1.0, my)), 0.0)     # only the opening sense
            weft = B.reinf["n_layers"] * B.reinf["A_weft"] / B.reinf["l_y"] * m["f_ru"] * abs(my) * r["A_true"] / B.reinf["t"]
            cost = 0.5 * m["f_c"] * (1.0 - abs(my)) * r["A_true"] + weft
        else:
            cost = tau * r["A"]
        if cost > 0.0:
            t = lp.var(("crease", k, p, q), 0.0, None, cost)
            crease_vars.append(t)
            for sg in (1.0, -1.0):
                row = _add({}, dv, sg)
                row[t] = -1.0
                lp.le(row, 0.0)

    for (k, p, q), r in data["contacts"].items():                # contacts: m . (u_p - u_q) >= 0 at the corners of the contact zone
        if p not in plate_segs or q not in plate_segs or k not in plate_segs[p] or k not in plate_segs[q]:
            continue
        mv = r["m"]
        for s in (r["s0"], r["s1"]):
            for z in (r["z0"], r["z1"]):
                du = _add({}, uy(p, k, z), mv[1])
                _add(du, uy(q, k, z), -mv[1])
                _add(du, uz(body(p), k, s), mv[2])
                _add(du, uz(body(q), k, s), -mv[2])
                lp.le(_add({}, du, -1.0), 0.0)

    bolt_vars = []
    V_R = B.p_bolt["V_R"] if bolts else 0.0
    for i, bt in enumerate(B.asm["bolts"]):                      # bolts: V_R |Delta u|, |.| bounded from above by a polygon
        s_b = bt["y"] - y_L
        if s_b <= 0.0:
            continue
        p, q = bt["members"]
        if p not in plate_segs or q not in plate_segs:
            continue
        k = segment(planes, s_b)
        kp, kq = near(p, k), near(q, k)
        z_b = float(bt["interface"][2])
        du_y = _add({}, uy(p, kp, z_b))
        _add(du_y, uy(q, kq, z_b), -1.0)
        du_z = _add({}, uz(body(p), kp, s_b))
        _add(du_z, uz(body(q), kq, s_b), -1.0)
        if V_R <= 0.0:
            continue
        t = lp.var(("bolt", i), 0.0, None, V_R)
        bolt_vars.append((i, t, du_y, du_z))
        for j in range(N_DIR):
            phi = 2.0 * math.pi * j / N_DIR
            row = _add({}, du_y, math.cos(phi) / math.cos(math.pi / N_DIR))
            _add(row, du_z, math.sin(phi) / math.cos(math.pi / N_DIR))
            row[t] = -1.0
            lp.le(row, 0.0)

    k_a = segment(planes, a)                                     # supports: u_z = 0 at s = a
    for b in supported:
        if b in body_segs:
            k = k_a if k_a in body_segs[b] else min(body_segs[b], key=lambda j: abs(j - k_a))
            lp.equal(uz(b, k, a), 0.0)

    sol = lp.solve()
    if sol.status != 0:
        raise RuntimeError(f"assembly mechanism LP: {sol.message}")
    x = sol.x
    per_plane = np.zeros(n_seg)
    for k, p, d in hinge_terms:
        per_plane[k] += x[d]
    rot = {}
    for b, ks in body_segs.items():
        for k in sorted(ks):
            if k - 1 in ks:
                rot[(b, k)] = float(x[lp.index[("w", b, k)]] - x[lp.index[("w", b, k - 1)]])
    slip = {}
    for i, t, du_y, du_z in bolt_vars:
        dy = sum(c * x[j] for j, c in du_y.items())
        dzv = sum(c * x[j] for j, c in du_z.items())
        slip[i] = math.hypot(dy, dzv)
    axes = {}                                                   # the axis of every plate in its hinge: Delta(z0) = 0
    for k, p, d in hinge_terms:
        if (k, p) in axes:
            continue
        dw = x[lp.index[("w", body(p), k)]] - x[lp.index[("w", body(p), k - 1)]]
        dv = x[lp.index[("vy", p, k)]] - x[lp.index[("vy", p, k - 1)]]
        axes[(k, p)] = float(dv / dw) if abs(dw) > 1e-9 else None
    D_hinge = float(per_plane.sum())
    D_crease = float(sum(x[t] * lp.cost[t] for t in crease_vars))
    D_bolt = float(sum(x[t] * lp.cost[t] for _, t, _, _ in bolt_vars))
    return dict(F=2.0 * sol.fun / 1e3, D=dict(hinge=2.0 * D_hinge / 1e3, crease=2.0 * D_crease / 1e3, bolt=2.0 * D_bolt / 1e3),
                per_plane=2.0 * per_plane / 1e3, rot=rot, slip=slip, axes=axes, n_var=len(lp.cost), n_row=len(lp.ub) + len(lp.eq),
                w={(b, k): float(x[lp.index[("w", b, k)]]) for b, ks in body_segs.items() for k in ks},
                v={(b, k): float(x[lp.index[("v", b, k)]]) for b, ks in body_segs.items() for k in ks})


def run_assembly(recalculate=False, step=25.0):
    """The mechanisms of segments of the WB1.0 assembly as tested (facet_beam.wb10_assembly, the material of the FE runs), cached in
    outputs/analytical/cache: creases free, at tau_R = f_t, Coulomb; each with the bolts at V_R and with the bolts failed."""
    path = CACHE / f"wb10_assembly_mechanism_v{VERSION}.pkl"
    if path.exists() and not recalculate:
        return pickle.loads(path.read_bytes())
    t0 = time.time()
    B = fb.wb10_assembly(2)
    fe = bb.wb10_case()
    y_L = float(B.asm["load"][1])
    a = min(abs(y - y_L) for y, _ in B.asm["supports"])
    loaded = set()
    for f in fe["loads"][0]["facets"]:                           # the FE pushes the webs of these pieces
        loaded.add(B.body_of[f[0]])
    supported = set()
    for sp in fe["supports"]:                                    # the FE supports these pieces; the half s >= 0
        if sp["line"][0][1] > y_L:
            supported.add(B.body_of[sp["module"]])
    planes = assembly_planes(B, y_L, a, step=step)
    data = assembly_data(B, planes, y_L)
    t_data = time.time() - t0
    variants = {}
    for name, mode, tau in (("free", "slide", 0.0), ("f_t", "slide", B.m["f_t"]), ("coulomb", "coulomb", 0.0)):
        for bolts in (True, False):
            t1 = time.time()
            r = assembly_bound(B, data, planes, y_L, a, loaded, supported, mode=mode, tau=tau, bolts=bolts)
            r["seconds"] = time.time() - t1
            variants[(name, bolts)] = r
    main = variants[("free", True)]
    k_h = int(np.argmax(main["per_plane"]))
    sec = cut(B, y_L + planes[k_h])[0]
    mem = B.asm["members"]
    out = dict(y_L=y_L, a=a, planes=planes, loaded=sorted(loaded), supported=sorted(supported), variants=variants, k_hinge=k_h,
               s_hinge=planes[k_h], V_R=B.p_bolt["V_R"], s_u=B.p_bolt["s_u"], material=dict(B.m),
               section={p: dict(x=o["x"], z=o["z"], zr=o["zr"], xr=o["xr"], body=B.body_of[mem[p]["solid"]]) for p, o in sec.items()},
               names={b: B.by[sids[0]]["type"] for b, sids in _bodies(B).items()},
               seconds=dict(data=t_data, total=time.time() - t0))
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def _bodies(B):
    """{body: [solid indices]}, the piece first, its web after it."""
    bodies = {}
    for sid in sorted(B.body_of):
        bodies.setdefault(B.body_of[sid], []).append(sid)
    return bodies


def module_check(step=8.0):
    """The segment LP of the assembly on the WB1.0 module (one piece, loaded and supported): F [kN] with free and with Coulomb creases,
    which must equal the bounds of the single hinge (bound) scanned over y_h."""
    B = wb10_module()
    a, _ = span(B)
    planes = assembly_planes(B, 0.0, a, step=step)
    data = assembly_data(B, planes, 0.0)
    pieces = set(B.body_of.values())
    free = assembly_bound(B, data, planes, 0.0, a, pieces, pieces, mode="slide")["F"]
    coulomb = assembly_bound(B, data, planes, 0.0, a, pieces, pieces, mode="coulomb")["F"]
    return free, coulomb
