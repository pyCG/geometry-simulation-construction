"""
facet_beam - the folded modules as facet strips: every facet plate is a beam along y, joined to its neighbours by the shear of the plates

The FE of the WB1.0 module (simulations/WB1.0_module_Cem2, which follows the tests) shows that a cut of a folded module does not stay
plane: strips of the section at different heights slip against each other, each strip plane in itself, while the deflection is the same
across the width. So every facet plate is a member of bolted_beam with its own axial displacement u_p(y), all members share w(y), and
two plates that touch in a cut (at a crease, or face to face where solids are bonded) are joined by the shear of the plates between
their centroids (derived in notebooks/bolted_assembly.ipynb):

    q = k_pq (u_p - u_q),   k_pq = G L_c / (d_p + d_q)     [N/mm per mm of span]

L_c the length of their interface in the cut, d_p, d_q the distances from its middle to the centroids of the two plates in the cut,
G = E_c / (2 (1 + nu)). At a crease L_c = t and d = b/2: two half panels of a stringer-panel model in series. Plates of different bodies
(contact, not bonded) are joined only by the bolts.

The cut of every solid is rasterised (cells of `cell` mm, weights scaled to the exact area of the cut) and every cell goes to the plate
of its solid whose mid-plane segment in the cut is nearest. A plate is a pair of opposite faces of the solid at a distance t.
"""
import hashlib
import json
import math
import pickle
import time

import numpy as np
import scipy.sparse as sp

from . import bolted_beam as bb
from . import moment_curvature as mk

NU = 0.2


# ------------------------------------------------------------------------------------------------------------------ plates
def plates_of(solid, t_max=40.0):
    """The plates of a closed solid: pairs of antiparallel faces, t apart, whose outlines overlap; mid-plane outline P, normal n, t."""
    from shapely.geometry import Polygon
    X, faces, n, c, A = solid["X"], solid["faces"], solid["normals"], solid["centroids"], solid["areas"]

    def poly(f, o, e1, e2):
        P = Polygon([((q - o) @ e1, (q - o) @ e2) for q in X[f]])
        return P if P.is_valid else P.buffer(0)
    used, out = set(), []
    for i in np.argsort(-np.asarray(A)):
        if i in used:
            continue
        t1 = np.array([1.0, 0, 0]) if abs(n[i][0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(n[i], t1); e1 /= np.linalg.norm(e1); e2 = np.cross(n[i], e1)
        Pi, best = poly(faces[i], c[i], e1, e2), None
        for j in range(len(faces)):
            if j == i or j in used or n[i] @ n[j] > -0.999:
                continue
            t = -float((c[j] - c[i]) @ n[i])
            if not (0.5 < t < t_max):
                continue
            Pj = poly(faces[j], c[i], e1, e2)
            if Pi.intersection(Pj).area < 0.3 * min(Pi.area, Pj.area):
                continue
            if best is None or t < best[0]:
                best = (t, j)
        if best:
            t, j = best
            used |= {int(i), int(j)}
            P = X[faces[i]] - 0.5 * t * n[i]
            out.append(dict(P=P, n=np.asarray(n[i], float), t=t, y0=float(P[:, 1].min()), y1=float(P[:, 1].max())))
    return out


def segment_at(P, y):
    """The segment (x0, z0, x1, z1) where the plane y cuts the mid-plane outline P, or None."""
    d = P[:, 1] - y
    q = []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if d[i] * d[j] < 0.0:
            t = d[i] / (d[i] - d[j])
            q.append(P[i] + t * (P[j] - P[i]))
    if len(q) < 2:
        return None
    q = np.array(q)[:, [0, 2]]
    D = np.linalg.norm(q[:, None] - q[None], axis=2)
    a, b = np.unravel_index(np.argmax(D), D.shape)
    return np.r_[q[a], q[b]]


def _dist_seg(x, z, s):
    p0, p1 = s[:2], s[2:]
    v = p1 - p0
    L2 = float(v @ v) or 1e-12
    t = np.clip(((x - p0[0]) * v[0] + (z - p0[1]) * v[1]) / L2, 0.0, 1.0)
    return np.hypot(x - p0[0] - t * v[0], z - p0[1] - t * v[1])


def raster(solid, y, cell, a_warp):
    """Cells (ix, iz, x, z, area) of the cut y of a solid, areas scaled to the exact area of the cut, and its warp rovings (x, z, A c, c)."""
    import shapely
    shape = mk.cut_polygons([solid], y, (-1e9, 1e9))
    if shape.is_empty or shape.area <= 0.0:
        return None
    x0, z0, x1, z1 = shape.bounds
    ix = np.arange(math.floor(x0 / cell), math.ceil(x1 / cell) + 1)
    iz = np.arange(math.floor(z0 / cell), math.ceil(z1 / cell) + 1)
    IX, IZ = np.meshgrid(ix, iz, indexing="ij")
    X, Z = (IX.ravel() + 0.5) * cell, (IZ.ravel() + 0.5) * cell
    inside = shapely.contains_xy(shape, X, Z)
    if not inside.any():
        return None
    a = np.full(int(inside.sum()), shape.area / inside.sum())
    xr, zr, cr = [], [], []
    for per_dir in (solid.get("X_LR") or {}).values():
        Xr, I = per_dir["warp"]
        Xr, I = np.asarray(Xr, float), np.asarray(I, int).reshape(-1, 2)
        if not len(I):
            continue
        p0, p1 = Xr[I[:, 0]], Xr[I[:, 1]]
        d0, d1 = p0[:, 1] - y, p1[:, 1] - y
        hit = d0 * d1 < 0.0
        t = d0[hit] / (d0[hit] - d1[hit])
        q = p0[hit] + t[:, None] * (p1[hit] - p0[hit])
        v = p1[hit] - p0[hit]
        xr += q[:, 0].tolist(); zr += q[:, 2].tolist()
        cr += (np.abs(v[:, 1]) / np.linalg.norm(v, axis=1)).tolist()
    cr = np.asarray(cr, float)
    return dict(ix=IX.ravel()[inside], iz=IZ.ravel()[inside], x=X[inside], z=Z[inside], a=a,
                xr=np.asarray(xr, float), zr=np.asarray(zr, float), ar=a_warp * cr, cr=cr)


# ------------------------------------------------------------------------------------------------------------------ model
class FacetBeam(bb.BoltedBeam):
    """Facet plates as members of bolted_beam. solids: closed solids with X_LR; bodies: lists of solid indices bonded together;
    bolts: records with ref, new (solid indices), interface, u (axis); supports [(y, holds u)]; load ("point", y) or ("uniform",)."""

    def __init__(self, solids, bodies, bolts, supports, load, rho=None, m=mk.LC3, p_bolt=None, mode="bolted", h_el=15.0, cell=2.5,
                 tag="facets", recalculate=False, links=True, reinf=None, shear=False, cracked=True, secant=False):
        self.cell, self.links_on, self.G_c = float(cell), bool(links), m["E_c"] / (2.0 * (1.0 + NU))
        self.shear_on, self.cracked = bool(shear), bool(cracked)
        self.secant = bool(secant)                                # secant slopes of the link and shear laws (Newton does not cycle at their kink)
        self.reinf = dict(reinf or dict(n_layers=2, A_warp=1.85, A_weft=0.67, l_x=12.7, l_y=12.7, t=15.0))
        by = {s["index"]: s for s in solids}
        members = []
        self.plates = {}
        for s in solids:
            ps = [p for p in plates_of(s) if abs(p["n"][1]) < 0.95]   # a plate normal to y (a web across the span) is cut through its face
            if not ps:                                           # a solid without plates along y is one member (its own outline)
                X = s["X"]
                ps = [dict(P=None, n=None, t=None, y0=float(X[:, 1].min()), y1=float(X[:, 1].max()))]
            self.plates[s["index"]] = []
            for k, p in enumerate(ps):
                self.plates[s["index"]].append(len(members))
                members.append(dict(y0=p["y0"], y1=p["y1"], solid=s["index"], plate=k, P=p["P"], n=p["n"], t=p["t"], key=(tag, s["index"], k),
                                    name=f"{s['type']}{s['index']}.{k}", types=(s["type"],), ids=(s["index"],), solids=[s]))
        self.body_of = {i: kb for kb, b in enumerate(bodies) for i in b}
        for b in bolts:                                          # each bolt joins the plates its interface point lies in
            yb = float(b["interface"][1])
            pick = []
            for sid in (b["ref"], b["new"]):
                cand = [(abs((np.asarray(b["interface"]) - members[k]["P"].mean(axis=0)) @ members[k]["n"]), k) for k in self.plates[sid]
                        if members[k]["P"] is not None and members[k]["y0"] - 1 <= yb <= members[k]["y1"] + 1 and segment_at(members[k]["P"], yb) is not None]
                pick.append(min(cand)[1] if cand else self.plates[sid][0])
            b["members"], b["y"] = tuple(pick), yb
            b["c"] = float(math.sqrt(max(0.0, 1.0 - np.asarray(b["u"])[1] ** 2)))
        X = np.vstack([s["X"] for s in solids])
        asm = dict(solids=solids, bolts=bolts, members=members, y_min=float(X[:, 1].min()), y_max=float(X[:, 1].max()),
                   width=float(X[:, 0].max() - X[:, 0].min()), z_min=float(X[:, 2].min()), z_max=float(X[:, 2].max()),
                   supports=supports, load=load, rho=rho, tag=tag)
        self.by = by
        super().__init__(dict(tag=tag), m=m, mode=mode, p_bolt=p_bolt, h_el=h_el, recalculate=recalculate, asm=asm)
        if self.shear_on:
            self._shear_field()

    def _shear_field(self):
        """The shear deflection w_s of the whole cut (derived in the notebook): w = w_b + w_s, the curvature of the members -w_b'' =
        -(w'' - w_s''), the shear strain gamma = w_s' with the energy int V gamma dy, V = A_s tau(gamma). w_s has its own Hermite dofs
        after all others and is held at the left support (its constant is free otherwise). A_s of a point is its area times d_z^2, d_z
        the vertical part of the plate's direction in the cut (1 for a member that is a whole solid, a web across the span)."""
        nn = len(self.y)
        base = self.ndof
        self.ws = base
        self.ndof = base + 2 * nn
        pad = lambda v: np.r_[v, np.zeros(2 * nn)]               # noqa: E731
        self.f_ext, self.f_g = pad(self.f_ext), pad(self.f_g)
        for name in ("K_link", "K_sup"):
            if getattr(self, name, None) is not None:
                getattr(self, name).resize((self.ndof, self.ndof))
        self.fixed = list(self.fixed) + [base + 2 * int(np.argmin(np.abs(self.y - self.supports[0][0])))]
        P = len(self.pts)
        e_of = np.array([q["e"] for q in self.pts])
        wsd = np.c_[base + 2 * e_of, base + 2 * e_of + 1, base + 2 * e_of + 2, base + 2 * e_of + 3]
        G = np.zeros((P, 11, 2))
        G[:, :7] = self.G
        G[:, 7:, 1] = -self.G[:, 3:7, 1]                         # k = -(w'' - w_s'')
        self.G, self.dofs = G, np.c_[self.dofs, wsd]
        r, c = np.meshgrid(np.arange(11), np.arange(11), indexing="ij")
        self._ri, self._ci = self.dofs[:, r.ravel()].ravel(), self.dofs[:, c.ravel()].ravel()
        mem = self.asm["members"]
        def share(n):                                            # in-plane d_z^2 of the plate in the cut: the inclined facets are the webs
            if n is None:                                        # of the folded section, the flat ones carry no vertical shear (a box girder)
                return 1.0
            return n[0] ** 2 / max(n[0] ** 2 + n[2] ** 2, 1e-12)
        dz2 = np.array([share(mem[self.beams[kb]["parts"][0]]["n"]) for kb in self.beam_of])
        A = np.bincount(self.oc, self.wc, minlength=P)
        key = {}
        for p, q in enumerate(self.pts):                         # one shear point per Gauss point of an element
            key.setdefault((q["e"], round(q["s"], 9)), []).append(p)
        n = len(key)
        self.s_dofs, self.s_B, self.s_wt, self.s_As = np.zeros((n, 4), int), np.zeros((n, 4)), np.zeros(n), np.zeros(n)
        for i, ((e, s), ps) in enumerate(sorted(key.items())):
            l = self.y[e + 1] - self.y[e]
            self.s_dofs[i] = [base + 2 * e, base + 2 * e + 1, base + 2 * e + 2, base + 2 * e + 3]
            self.s_B[i] = [(-6 * s + 6 * s * s) / l, 1 - 4 * s + 3 * s * s, (6 * s - 6 * s * s) / l, -2 * s + 3 * s * s]
            self.s_wt[i] = 0.5 * l
            self.s_As[i] = max(float((A[ps] * dz2[ps]).sum()), 1.0)      # 1 mm2 where no plate is cut (the free ends)
        r, c = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        self._sri, self._sci = self.s_dofs[:, r.ravel()].ravel(), self.s_dofs[:, c.ravel()].ravel()

    def shear_law(self, g):
        """tau and its slope for the shear strain gamma: G to f_t, then G_cr (cracked_shear_modulus), as the links."""
        a, g_cr = np.abs(g), self.m["f_t"] / self.G_c
        tau = np.where(a <= g_cr, self.G_c * a, self.m["f_t"] + self.G_cr * (a - g_cr)) * np.sign(g)
        if self.secant:
            return tau, np.where(a > g_cr, np.abs(tau) / np.maximum(a, 1e-30), self.G_c)
        return tau, np.where(a <= g_cr, self.G_c, self.G_cr)

    def _cache_key(self):
        d = json.dumps(dict(tag=self.asm["tag"], h_el=self.h_el, cell=self.cell, A=self.m["A_warp"], n=len(self.asm["members"])), sort_keys=True)
        return "facets_" + hashlib.sha1(d.encode()).hexdigest()[:12]

    def _sections(self, recalculate):
        mem = self.asm["members"]
        bb.CACHE.mkdir(parents=True, exist_ok=True)
        path = bb.CACHE / f"cuts_{self._cache_key()}.pkl"
        store = pickle.loads(path.read_bytes()) if path.exists() and not recalculate else {}
        n_new = 0
        G, cell = self.G_c, self.cell
        beam_of_member = {bm["parts"][0]: kb for kb, bm in enumerate(self.beams)}
        g = 1.0 / math.sqrt(3.0)
        pts, links = [], []
        zc, wc, oc, zr, ar, cr, orr = [], [], [], [], [], [], []
        for e in range(self.ne):
            ya, yb = self.y[e], self.y[e + 1]
            l = yb - ya
            for xi in (-g, g):
                s = 0.5 * (1.0 + xi)
                yg = ya + s * l
                assign = {}                                      # member -> (cells, rovings) at yg
                grid = {}                                        # body -> list of (ix, iz, member, x, z)
                for sid, sol in self.by.items():
                    X = sol["X"]
                    if not (X[:, 1].min() < yg < X[:, 1].max()):
                        continue
                    key = (sid, round(yg, 3))
                    if key not in store:
                        store[key] = raster(sol, yg, cell, self.m["A_warp"])
                        n_new += 1
                    r = store[key]
                    if r is None:
                        continue
                    ks = [k for k in self.plates[sid] if mem[k]["P"] is not None and mem[k]["y0"] < yg < mem[k]["y1"]]
                    segs = [(k, segment_at(mem[k]["P"], yg)) for k in ks]
                    segs = [(k, sg) for k, sg in segs if sg is not None and abs(mem[k]["n"][1]) < 0.95]
                    if segs:
                        D = np.vstack([_dist_seg(r["x"], r["z"], sg) for _, sg in segs])
                        own = np.array([k for k, _ in segs])[np.argmin(D, axis=0)]
                        Dr = np.vstack([_dist_seg(r["xr"], r["zr"], sg) for _, sg in segs]) if len(r["xr"]) else np.zeros((len(segs), 0))
                        own_r = np.array([k for k, _ in segs])[np.argmin(Dr, axis=0)] if len(r["xr"]) else np.zeros(0, int)
                    else:
                        own = np.full(len(r["x"]), self.plates[sid][0])
                        own_r = np.full(len(r["xr"]), self.plates[sid][0])
                    for k in np.unique(own):
                        sel = own == k
                        a = assign.setdefault(int(k), dict(z=[], a=[], x=[], zr=[], ar=[], cr=[]))
                        a["z"].append(r["z"][sel]); a["a"].append(r["a"][sel]); a["x"].append(r["x"][sel])
                    for k in np.unique(own_r):
                        sel = own_r == k
                        a = assign.setdefault(int(k), dict(z=[], a=[], x=[], zr=[], ar=[], cr=[]))
                        a["zr"].append(r["zr"][sel]); a["ar"].append(r["ar"][sel]); a["cr"].append(r["cr"][sel])
                    grid.setdefault(self.body_of.get(sid, sid), []).append((r["ix"], r["iz"], own, r["x"], r["z"]))
                pid = {}
                for kb, bm in enumerate(self.beams):             # one point per member covering the element, with or without fibres here
                    if not (bm["i0"] <= e < bm["i1"]):
                        continue
                    k = bm["parts"][0]
                    a = assign.get(k, dict(z=[], a=[], x=[], zr=[], ar=[], cr=[]))
                    p = len(pts)
                    pid[k] = p
                    pts.append(dict(e=e, s=s, l=l, wt=0.5 * l, beam=kb, y=yg))
                    if a["z"]:
                        z = np.concatenate(a["z"]); zc.append(z); wc.append(np.concatenate(a["a"])); oc.append(np.full(len(z), p))
                    if a["zr"]:
                        q = np.concatenate(a["zr"]); zr.append(q); ar.append(np.concatenate(a["ar"])); cr.append(np.concatenate(a["cr"]))
                        orr.append(np.full(len(q), p))
                if not self.links_on:
                    continue
                cen = {k: (np.average(np.concatenate(a["x"]), weights=np.concatenate(a["a"])),
                           np.average(np.concatenate(a["z"]), weights=np.concatenate(a["a"]))) for k, a in assign.items() if a["z"]}
                for parts in grid.values():                      # neighbouring cells of two plates of one body: their interface
                    IX = np.concatenate([q[0] for q in parts]); IZ = np.concatenate([q[1] for q in parts])
                    OWN = np.concatenate([q[2] for q in parts])
                    key = IX.astype(np.int64) * 100003 + IZ
                    order = np.argsort(key); ks = key[order]
                    for dx, dz in ((1, 0), (0, 1)):
                        nb = (IX + dx).astype(np.int64) * 100003 + (IZ + dz)
                        j = np.searchsorted(ks, nb)
                        ok = (j < len(ks)) & (ks[np.minimum(j, len(ks) - 1)] == nb)
                        a_i = np.flatnonzero(ok); b_i = order[j[ok]]
                        diff = OWN[a_i] != OWN[b_i]
                        a_i, b_i = a_i[diff], b_i[diff]
                        if not len(a_i):
                            continue
                        P, Q = np.minimum(OWN[a_i], OWN[b_i]), np.maximum(OWN[a_i], OWN[b_i])
                        xm = 0.5 * (IX[a_i] + IX[b_i] + 1.0) * cell; zm = 0.5 * (IZ[a_i] + IZ[b_i] + 1.0) * cell
                        for pq in set(zip(P.tolist(), Q.tolist())):
                            sel = (P == pq[0]) & (Q == pq[1])
                            if pq[0] not in pid or pq[1] not in pid or pq[0] not in cen or pq[1] not in cen:
                                continue
                            L_c = sel.sum() * cell
                            mx, mz = xm[sel].mean(), zm[sel].mean()
                            d = math.hypot(mx - cen[pq[0]][0], mz - cen[pq[0]][1]) + math.hypot(mx - cen[pq[1]][0], mz - cen[pq[1]][1])
                            links.append((e, s, 0.5 * l, beam_of_member[pq[0]], beam_of_member[pq[1]], G * L_c / max(d, cell), L_c, max(d, cell)))
        if n_new:
            path.write_bytes(pickle.dumps(store))
        self.n_cuts_new = n_new
        self._finish_sections(pts, zc, wc, oc, zr, ar, cr, orr)
        n = len(links)                                           # the links, integrated with the Gauss points of their element
        self.n_links = n
        self.K_link = None
        self.l_dofs = np.zeros((n, 6), int)
        self.l_B = np.zeros((n, 6))
        self.l_wt, self.l_k, self.l_Lc = np.zeros(n), np.zeros(n), np.zeros(n)
        for i, (e, s, wt, kp, kq, k, L_c, d) in enumerate(links):
            Lq = np.array([2 * (s - 0.5) * (s - 1), -4 * s * (s - 1), 2 * s * (s - 0.5)])
            self.l_dofs[i] = [self.beams[kp]["u_node"][e], self.beams[kp]["u_mid"][e], self.beams[kp]["u_node"][e + 1],
                              self.beams[kq]["u_node"][e], self.beams[kq]["u_mid"][e], self.beams[kq]["u_node"][e + 1]]
            self.l_B[i] = np.r_[Lq, -Lq]
            self.l_wt[i], self.l_k[i], self.l_Lc[i] = wt, k, L_c
        r, c = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
        self._lri, self._lci = self.l_dofs[:, r.ravel()].ravel(), self.l_dofs[:, c.ravel()].ravel()
        self.G_cr = cracked_shear_modulus(self.m, self.reinf) if self.cracked else self.G_c    # cracked=False: the links stay at G

    def link_law(self, du):
        """Shear flow q [N/mm] and its slope of every link for the slip du: k du up to the cracking of the panels, tau = q / L_c = f_t,
        then the slope k G_cr / G of the cracked panels (cracked_shear_modulus); nonlinear elastic like the laws of the sections."""
        k, q_cr = self.l_k, self.m["f_t"] * self.l_Lc
        a = np.abs(du)
        du_cr = q_cr / k
        k_cr = k * self.G_cr / self.G_c
        q = np.where(a <= du_cr, k * a, q_cr + k_cr * (a - du_cr)) * np.sign(du)
        if self.secant:
            return q, np.where(a > du_cr, np.abs(q) / np.maximum(a, 1e-30), k)
        dq = np.where(a <= du_cr, k, k_cr)
        return q, dq

    def assemble(self, x, failed):
        f, K, st = super().assemble(x, failed)
        if self.n_links:
            du = np.einsum("li,li->l", self.l_B, x[self.l_dofs])
            q, dq = self.link_law(du)
            np.add.at(f, self.l_dofs.ravel(), (self.l_B * (self.l_wt * q)[:, None]).ravel())
            Kl = np.einsum("li,lj->lij", self.l_B, self.l_B) * (self.l_wt * dq)[:, None, None]
            K = (K + sp.coo_matrix((Kl.ravel(), (self._lri, self._lci)), shape=K.shape)).tocsc()
            st["link_du"], st["link_q"] = du, q
        if self.shear_on:
            g = np.einsum("si,si->s", self.s_B, x[self.s_dofs])
            tau, dt = self.shear_law(g)
            np.add.at(f, self.s_dofs.ravel(), (self.s_B * (self.s_wt * self.s_As * tau)[:, None]).ravel())
            Ks = np.einsum("si,sj->sij", self.s_B, self.s_B) * (self.s_wt * self.s_As * dt)[:, None, None]
            K = (K + sp.coo_matrix((Ks.ravel(), (self._sri, self._sci)), shape=K.shape)).tocsc()
            st["gamma"] = g
        return f, K, st


def cracked_shear_modulus(m, reinf):
    """Shear modulus of a cracked facet: the two orthogonal grids as ties, the concrete as struts at 45 degrees [Vecchio and Collins 1986]:
        gamma = tau (1 / (rho_w E_r) + 1 / (rho_f E_r) + 4 / E_c),  rho = n_layers A / (l t)."""
    n, t = reinf["n_layers"], reinf["t"]
    rho_w, rho_f = n * reinf["A_warp"] / (reinf["l_x"] * t), n * reinf["A_weft"] / (reinf["l_y"] * t)
    return 1.0 / (1.0 / (rho_w * m["E_r"]) + 1.0 / (rho_f * m["E_r"]) + 4.0 / m["E_c"])


# ------------------------------------------------------------------------------------------------------------------ cases
WB10_MODULE = bb.SIM / "WB1.0_module_Cem2_nl_case.json"


def wb10_module(n_layers=2, links=True, **kw):
    """The WB1.0 module test as the FE run WB1.0_module_Cem2: TMS module and its web (bonded), supports on the lines y = +-286.4, the
    line load at y = 0, self-weight, the material of the run."""
    from .geometry import assembly_solids, build_module, resolve_instructions
    c = json.loads(WB10_MODULE.read_text())
    mod = build_module({**c["parameters"], "l_x": 12.7, "l_y": 12.7, "n_layers": int(n_layers)})
    solids = assembly_solids(mod, c["kind"], resolve_instructions(c["assembly"]), web=c.get("web"))
    ys = sorted({round(float(s["line"][0][1]), 2) for s in c["supports"] if "line" in s})
    m = kw.pop("m", None) or bb.wb10_material(c)
    r = dict(n_layers=int(n_layers), A_warp=c["material"]["A_warp"], A_weft=c["material"]["A_weft"], l_x=12.7, l_y=12.7, t=float(c["parameters"]["h"]))
    return FacetBeam(solids, [[s["index"] for s in solids]], [], [(ys[0], True), (ys[-1], False)], ("point", 0.0),
                     rho=c["material"]["rho_c"], m=m, mode="none", tag=f"wb10_module_nl{n_layers}", links=links, reinf=r, **kw)


def wb10_assembly(n_layers=2, p_bolt=None, links=True, **kw):
    """The WB1.0 2 x 2 stacking of the FE run with facet members (bolted_beam.wb10_assembly gives the solids, bodies and bolts)."""
    fe = bb.wb10_case()
    A = bb.wb10_assembly(n_layers, fe)
    m = kw.pop("m", None) or bb.wb10_material(fe)
    of = {i: k for k, mm in enumerate(A["members"]) for i in mm["ids"]}
    from .geometry import touching_facets
    from . import real_assembly as ra
    role = {s["index"]: s.get("role") for s in A["solids"]}
    parent = {s["index"]: s["index"] for s in A["solids"]}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in A["bonded"]:                                     # the pairs the FE bonds (bolted_beam.bonded_pairs)
        parent[find(i)] = find(j)
    bodies = {}
    for s in A["solids"]:
        bodies.setdefault(find(s["index"]), []).append(s["index"])
    t = min(min(b["t_ref"], b["t_new"]) for b in A["bolts"])
    r = dict(n_layers=int(n_layers), A_warp=fe["material"]["A_warp"], A_weft=fe["material"]["A_weft"], l_x=12.7, l_y=12.7, t=float(fe["parameters"]["h"]))
    return FacetBeam(A["solids"], list(bodies.values()), A["bolts"], A["supports"], A["load"], rho=A["rho"], m=m,
                     p_bolt=p_bolt or bb.bolt_law(m["f_c"], t=t), mode="bolted", tag=f"wb10_assembly_nl{n_layers}", links=links, reinf=r, **kw)


def fe_compression(m, law="c2", run="WB1.0_module_Cem2"):
    """The material m with the compression of the FE run: M7's uniaxial curve at the mean band of that run's mesh, with the constants
    of the equivalence fit (outputs/material_equivalence.json, nlrun.laws_of; Cementitious2's compression is fitted to the same curve),
    to 40 per mille; eps_cu becomes the strain at its peak, the crushing limit of both FE laws."""
    from . import microplane as mp
    meta = json.loads((bb.SIM / f"{run}_nl_meta.json").read_text())
    h = round(float(meta["bands"][1]), 1)
    eq = json.loads((bb.SIM.parent / "outputs" / "material_equivalence.json").read_text())
    key = "m7_%.1f_%.4f_%.2f_%.5f_h%.1f" % (m["E_c"], m["f_t"], m["f_c"], meta["analysis"]["G_F"], h)
    v = eq[key]
    e = np.linspace(0.0, 0.04, 401)[1:]
    s, _, _ = mp.uniaxial(mp.M7(E=m["E_c"], nu=0.2, fc=m["f_c"], k1=v["k1"], c17=v["c17"], h0=v["h0"]), -e, h=h)
    ce, cs = np.r_[0.0, e], np.r_[0.0, -np.asarray(s)]
    return dict(m, comp_curve=(ce, cs), eps_cu=float(ce[int(np.argmax(cs))]), band=h)


def run_assembly(variant="shear_fe", recalculate=False, run="WB1.0_assembly_quarter_nopad_roller_Cem2", w_max=40.0, tol=1e-3, secant=True):
    """One cached curve of the WB1.0 assembly test (wb10_assembly, two layers, bolt law, cracked links, shear of the inclined facets),
    arc-length from the self-weight; "cracked" and "cracked_fe" the same without the shear deflection of the inclined facets (22 Nov
    2026: with it Newton diverges on the assembly from the first load step, the pair w, w_s at y = -45 to -57 mm swinging by 1e5 N;
    without it 2 to 9 iterations). "shear" with the compression of moment_curvature (crushing at eps_cu 3.5 per mille, as the run cached
    in wb10_assembly_facets_shear_nl2.pkl), "shear_fe" with the compression of the FE laws at the mean band of the FE run `run`.
    F [kN] includes G of the tests (bolted_steps.G_TEST = 2.76 kN), as the test records. tol: the residual relative to the applied
    force (self-weight + load); 1e-3 because the shear field of the assembly stalls Newton at about 2 N under its 2.76 kN self-weight
    (points flipping across the kink of the shear law at f_t), below the 0.1 N floor of the default 1e-5 (22 Nov 2026)."""
    path = bb.CACHE / f"wb10_assembly_facets_{variant}_v{bb.VERSION}.pkl"
    if path.exists() and not recalculate:
        return pickle.loads(path.read_bytes())
    t0 = time.time()
    m = fe_compression(bb.wb10_material(), run=run) if variant.endswith("_fe") else None
    shear = variant.startswith("shear")                          # "cracked*": cracked links only, no shear deflection of the inclined facets
    B = wb10_assembly(2, cracked=True, shear=shear, recalculate=recalculate, secant=secant, **({"m": m} if m else {}))
    res = B.solve_arc(w_max=w_max, tol=tol)
    out = dict(variant=variant, w=np.asarray(res["w"]), F=np.asarray(res["q"]) / 1e3 + 2.76, stop=res.get("stop"),
               events=sorted((v["w"], k) for k, v in res["first"].items()), roving=np.asarray(res["roving"]), crush=np.asarray(res["crush"]),
               seconds=time.time() - t0, band=(m or {}).get("band"), eps_cu=(m or B.m)["eps_cu"], tol=tol, secant=secant)
    path.write_bytes(pickle.dumps(out))
    return out


def run_module(variant="cracked", recalculate=False):
    """One cached curve of the WB1.0 module test (setup of wb10_module): "bonded" (one plane section per cut, the plane-section beam),
    "uncracked" (facet members, links at G), "cracked" (facet members, links at G up to f_t, then G_cr), "shear" (cracked links and the
    shear deflection of the inclined facets, the same law)."""
    path = bb.CACHE / f"wb10_module_{variant}_v{bb.VERSION}.pkl"
    if path.exists() and not recalculate:
        return pickle.loads(path.read_bytes())
    t0 = time.time()
    if variant == "bonded":
        from .geometry import assembly_solids, build_module, resolve_instructions
        c = json.loads(WB10_MODULE.read_text())
        mod = build_module({**c["parameters"], "l_x": 12.7, "l_y": 12.7, "n_layers": 2})
        S = assembly_solids(mod, c["kind"], resolve_instructions(c["assembly"]), web=c.get("web"))
        X = np.vstack([q["X"] for q in S])
        ys = sorted({round(float(q["line"][0][1]), 2) for q in c["supports"] if "line" in q})
        asm = dict(solids=S, bolts=[], members=[dict(y0=float(X[:, 1].min()), y1=float(X[:, 1].max()), solids=S, types=("E", "W"),
                                                    key=("wb10_module_bonded",), ids=tuple(q["index"] for q in S), name="module")],
                   y_min=float(X[:, 1].min()), y_max=float(X[:, 1].max()), width=float(np.ptp(X[:, 0])), z_min=float(X[:, 2].min()),
                   z_max=float(X[:, 2].max()), supports=[(ys[0], True), (ys[-1], False)], load=("point", 0.0), rho=c["material"]["rho_c"],
                   tag="wb10_module_bonded")
        B = bb.BoltedBeam(c["parameters"], m=bb.wb10_material(c), mode="none", asm=asm, recalculate=recalculate)
    elif variant == "shear_fe":                                  # "shear" with the compression of the FE laws (fe_compression)
        B = wb10_module(2, cracked=True, shear=True, recalculate=recalculate, m=fe_compression(bb.wb10_material()))
    else:
        B = wb10_module(2, cracked=(variant != "uncracked"), shear=(variant == "shear"), recalculate=recalculate)
    res = B.solve(w_max=12.0, dw=0.05 if variant == "bonded" else 0.1)
    out = dict(variant=variant, w=np.asarray(res["w"]), F=np.asarray(res["q"]) / 1e3, stop=res["stop"],
               events=sorted((v["w_event"], k) for k, v in res["first"].items()), seconds=time.time() - t0,
               members=len(B.asm["members"]), links=getattr(B, "n_links", 0), G_cr=getattr(B, "G_cr", None), G_c=getattr(B, "G_c", None))
    path.write_bytes(pickle.dumps(out))
    return out
