"""
bolted_beam - the bolted waterbomb assembly along its span: one beam per module, one deflection, bolts in shear between them

Along the span y no module runs through: the full modules E and the half modules (V, Q) overlap over long laps, where their plates
lie stacked and four bolts per pair cross them nearly normal to the plates. The assembly is therefore a set of beams, one per module
(the two halves side by side in x joined into one), each with its own axial displacement u_m(y) and all with the one deflection w(y)
of the stacked plates in contact. The bolts couple the u_m by their slip [Dall'Asta and Zona 2002].

    eps_m(y, z) = u_m'(y) + k(y) (z_ref - z),   k = -w''(y)      (plane sections in each module, w downward positive)
    s_b = c_b (u_A(y_b) - u_B(y_b))                               (the slip of bolt b along the interface; the rotation is shared)
    V_b = V(s_b)                                                   (the bolt law, assumed: bolt_law)

The sections of each module are cuts of that module alone, with the laws of moment_curvature (sigma_c, sigma_r): b(z) of the cut and
the warp rovings that cross it. mode="bonded" puts all modules of a cut into one section (the cut of moment_curvature.folded, merged),
mode="none" keeps only the shared deflection.

Discrete form: Hermite cubics for w, quadratic u_m per element, two Gauss points; displacement control on w at mid-span. Units N, mm.
The derivation and the results are in notebooks/bolted_assembly.ipynb.
"""
import hashlib
import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from . import moment_curvature as mk

CACHE = Path(__file__).resolve().parents[1] / "outputs" / "bolted_assembly" / "cache"
WB20 = Path(__file__).resolve().parents[3] / "1_geometry" / "01_differentiable_geometry" / "WB2.0" / "wb20_parameters.json"
VERSION = 4                                               # in the cache keys of the runs
Z_REF = 0.0                                               # reference height of every module [mm], global z


def hms(sec):
    """A computation time as 0h30m20s."""
    sec = int(round(sec))
    return "%dh%02dm%02ds" % (sec // 3600, sec % 3600 // 60, sec % 60)


def wb20_design():
    """The seven module parameters of WB2.0 (wb20_parameters.json)."""
    return dict(json.loads(WB20.read_text())["module"])


# ------------------------------------------------------------------------------------------------------------------ bolt law
def bolt_law(f_c, d_b=10.0, t=14.7, f_ub=800.0, A_s=58.0, alpha_v=0.6, g=0.0, s_u=6.0, beta=0.7087, a=0.4, k_min=1.0):
    """The assumed law of one bolt in shear (no test exists), slip s along the interface [mm], force V [N]:

        V_R  = min(alpha_v f_ub A_s,  f_c d_b t)                              [EN 1993-1-8 Tab. 3.4; EN 1992-1-1 Eq. 6.63, A_c1 = A_c0]
        V_O(x) = V_R (1 - exp(-beta x))^a,  x = |s| - g                       [Ollgaard et al. 1971: beta = 18/in = 0.7087/mm, a = 2/5]
        k_sc = 0.7 V_R / x_07,  V_O(x_07) = 0.7 V_R                           [EN 1994-1-1 A.3(3)]
        V(s) = sign(s) min(k_sc x, V_O(x))  for 0 <= x <= s_u,   0 past s_u   [EN 1994-1-1 6.6.1.1(5): s_u = 6 mm]

    g is the clearance of the hole (0: the model's holes, which have no openings). k_min [N/mm] is a residual stiffness that keeps the
    axial motion of a module in the clearance determined (4 N at 4 mm). Mean values, no partial factors."""
    v_s, v_b = alpha_v * f_ub * A_s, f_c * d_b * t
    v_r = min(v_s, v_b)
    x07 = -math.log(1.0 - 0.7 ** (1.0 / a)) / beta
    return dict(V_R=v_r, V_s=v_s, V_b=v_b, g=float(g), s_u=float(s_u), beta=float(beta), a=float(a), k_min=float(k_min),
                x07=x07, k_sc=0.7 * v_r / x07, d_b=d_b, t=t, f_ub=f_ub, A_s=A_s, alpha_v=alpha_v)


def bolt_force(s, p, failed=None):
    """V(s) and dV/ds of the bolt law p for slips s [mm]; failed bolts keep only k_min. p with k_rigid: linear, no limit."""
    s = np.asarray(s, float)
    if p.get("k_rigid"):
        return p["k_rigid"] * s, np.full(s.shape, float(p["k_rigid"]))
    x = np.abs(s) - p["g"]
    act = (x >= 0.0) & (x <= p["s_u"])
    if failed is not None:
        act &= ~failed
    if p["V_R"] <= 0.0:
        return p["k_min"] * s, np.full(s.shape, p["k_min"])
    xp = np.maximum(x, 0.0)
    e = np.exp(-p["beta"] * xp)
    lin = xp <= p["x07"]
    core = np.where(lin, p["k_sc"] * xp, p["V_R"] * (1.0 - e) ** p["a"])
    with np.errstate(divide="ignore", invalid="ignore"):
        dcore = np.where(lin, p["k_sc"], p["V_R"] * p["a"] * p["beta"] * e * (1.0 - e) ** (p["a"] - 1.0))
    v = p["k_min"] * s + np.where(act, np.sign(s) * core, 0.0)
    dv = p["k_min"] + np.where(act, dcore, 0.0)
    return v, dv


# ------------------------------------------------------------------------------------------------------------------ geometry
def assembly(design, n_y=3, n_l=1):
    """The solids and bolts of the 1 x n_y bolted assembly (TMSEB) of a design, and its modules grouped into members along y."""
    from .geometry import assembly_solids, bolt_records, build_module, resolve_instructions
    mod = build_module({**{k: float(v) for k, v in design.items()}, "l_x": 12.7, "l_y": 12.7, "n_layers": int(n_l)})
    ins = resolve_instructions({"n_x": 1, "n_y": int(n_y)})
    solids = assembly_solids(mod, "TMSEB", ins)
    bolts = bolt_records(mod, "TMSEB", ins, solids)
    groups = {}
    for s in solids:
        y = s["X"][:, 1]
        groups.setdefault((round(float(y.min()), 3), round(float(y.max()), 3)), []).append(s)
    members = []
    for (y0, y1), ss in sorted(groups.items()):
        members.append(dict(y0=y0, y1=y1, solids=ss, types=tuple(sorted(s["type"] for s in ss)), key=tuple(sorted(s["type"] for s in ss)),
                            ids=tuple(s["index"] for s in ss), name="+".join(sorted(s["type"] for s in ss))))
    of = {i: k for k, m in enumerate(members) for i in m["ids"]}
    for b in bolts:
        b["members"] = (of[b["ref"]], of[b["new"]])
        b["y"] = float(b["interface"][1])
        b["c"] = float(math.sqrt(max(0.0, 1.0 - b["u"][1] ** 2)))      # cosine of y with the interface plane
    X = np.vstack([s["X"] for s in solids])
    return dict(solids=solids, bolts=bolts, members=members, y_min=float(X[:, 1].min()), y_max=float(X[:, 1].max()),
                width=float(X[:, 0].max() - X[:, 0].min()), z_min=float(X[:, 2].min()), z_max=float(X[:, 2].max()))


SIM = Path(__file__).resolve().parents[1] / "simulations"


def wb10_case():
    """The case of the WB1.0 2 x 2 assembly as tested, the whole of it: presets.wb10_assembly (two textile layers, the WB1.0 deck
    material, line supports 1500 mm apart, the load on the web tops of the middle row)."""
    from .presets import wb10_assembly as preset
    return preset(law="c2", quarter=False)


def wb10_material(case=None):
    """The material of the WB1.0 assembly run (its case: the ATENA deck values) in the form of moment_curvature; s and eps_cu, which the
    FE law does not have, from DECK (s the roving spacing 12.7 mm, eps_cu 3.5 per mille of EN 1992-1-1)."""
    c = (case or wb10_case())["material"]
    return dict(mk.DECK, E_c=c["E_c"], f_c=c["f_c"], f_t=c["f_ct"], G_F=c["G_F"], E_r=c["E_r"], f_ru=c["f_ru"], A_warp=c["A_warp"])


def bonded_pairs(R, solids):
    """The pairs of solids the FE bonds. Package stacking (no pads, since 18 Nov 2026): the bonded interfaces of real_assembly.build
    (web on its piece); the pieces touch in contact and are joined by the bolts only. Real stacking with pads: every touching pair but
    pad on corner (the rule before)."""
    if R.get("stacking") == "package":
        return [(i["a"], i["b"]) for i in R["interfaces"] if i["mode"] == "bonded"]
    from .geometry import touching_facets
    role = {s["index"]: s.get("role") for s in solids}
    return [(i, j) for i, _, j, _ in touching_facets(solids) if {role[i], role[j]} != {"pad", "corner"}]


def wb10_assembly(n_layers=2, case=None):
    """The tested WB1.0 2 x 2 stacking of the FE run (real_assembly.build: lower pieces, corner modules on 8 mm pads, webs, 32 bolts),
    with n_layers textile layers. Bodies: the solids joined by the bonded ties of the FE (every touching pair but pad on corner);
    members: the bodies of one y extent."""
    from . import real_assembly as ra
    from .geometry import build_module, touching_facets
    case = case or wb10_case()
    R = ra.build({**case["parameters"], "l_x": 12.7, "l_y": 12.7, "n_layers": int(n_layers)}, grid=case["assembly"],
                 t_pad=case["real"]["t_pad"], web_top=case["real"]["web_top"], kind=case["kind"],
                 stacking=case["real"].get("stacking", "real"))    # the preset's stacking (package, no pads, since 18 Nov 2026)
    solids = R["solids"]
    bolts = ra.bolts(solids)
    role = {s["index"]: s.get("role") for s in solids}
    parent = {s["index"]: s["index"] for s in solids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in bonded_pairs(R, solids):
        parent[find(i)] = find(j)
    bodies = {}
    for s in solids:
        bodies.setdefault(find(s["index"]), []).append(s)
    groups = {}
    for ss in bodies.values():
        y = np.vstack([s["X"] for s in ss])[:, 1]
        groups.setdefault((round(float(y.min()), 1), round(float(y.max()), 1)), []).extend(ss)
    members = []
    for (y0, y1), ss in sorted(groups.items()):
        main = sorted(s["type"] for s in ss if s.get("role") not in ("pad", "web"))
        members.append(dict(y0=y0, y1=y1, solids=ss, types=tuple(main), key=("wb10", int(n_layers), y0, y1), ids=tuple(s["index"] for s in ss),
                            name="+".join(main)))
    of = {i: k for k, m in enumerate(members) for i in m["ids"]}
    for b in bolts:
        b["members"] = (of[b["ref"]], of[b["new"]])
        b["y"] = float(b["interface"][1])
        b["c"] = float(math.sqrt(max(0.0, 1.0 - b["u"][1] ** 2)))
    X = np.vstack([s["X"] for s in solids])
    sup = sorted({round(float(l["line"][0][1]), 2) for l in case["supports"]})
    fix_u = {round(float(l["line"][0][1]), 2) for l in case["supports"] if "y" in l["directions"]}
    return dict(solids=solids, bolts=bolts, members=members, y_min=float(X[:, 1].min()), y_max=float(X[:, 1].max()),
                width=float(X[:, 0].max() - X[:, 0].min()), z_min=float(X[:, 2].min()), z_max=float(X[:, 2].max()),
                supports=[(y, y in fix_u) for y in sup], support_lines=case["supports"], load=("point", float(case["facts"]["y_c"])), rho=float(case["material"]["rho_c"]),
                tag=f"wb10_nl{int(n_layers)}", bonded=bonded_pairs(R, solids))


def cut(solids, y, n_z, a_warp):
    """Fibres of the cut y of some solids: concrete layers (z, b dz) and the warp rovings crossing it (z, A c, c); None if empty."""
    import shapely
    shape = mk.cut_polygons(solids, y, (-1e9, 1e9))
    if shape.is_empty or shape.area <= 0.0:
        return None
    x0, z0, x1, z1 = shape.bounds
    dz = (z1 - z0) / n_z
    z = z0 + (np.arange(n_z) + 0.5) * dz
    lines = shapely.linestrings([[(x0 - 1.0, v), (x1 + 1.0, v)] for v in z])
    b = shapely.length(shapely.intersection(shape, lines))
    z_r, c_r = [], []
    for s in solids:
        for per_dir in (s.get("X_LR") or {}).values():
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
            z_r += q[:, 2].tolist()
            c_r += (np.abs(v[:, 1]) / np.linalg.norm(v, axis=1)).tolist()
    z_r, c_r = np.asarray(z_r, float), np.asarray(c_r, float)
    keep = b > 0.0
    return dict(zc=z[keep], wc=b[keep] * dz, zr=z_r, ar=a_warp * c_r, cr=c_r)


# ------------------------------------------------------------------------------------------------------------------ model
class BoltedBeam:
    """The 1 x n_y bolted assembly of a design as beams along y. mode: "bolted" (bolt law p_bolt, default bolt_law of m),
    "bonded" (every cut one section) or "none" (shared deflection only). h_el: element length [mm], n_z: concrete layers per cut."""

    def __init__(self, design=None, n_y=3, n_l=1, m=mk.LC3, mode="bolted", p_bolt=None, h_el=15.0, n_z=120, recalculate=False, asm=None):
        """asm: a prebuilt assembly (wb10_assembly) with its supports [(y, holds u)], load ("point", y) and density rho [kg/mm3] for the
        self-weight; without it the 1 x n_y package assembly of design, simply supported at its ends under a uniform load."""
        self.design = dict(design or wb20_design())
        self.n_y, self.n_l, self.m, self.mode, self.h_el, self.n_z = int(n_y), int(n_l), dict(m), mode, float(h_el), int(n_z)
        self.p_bolt = p_bolt or bolt_law(m["f_c"])
        if mode == "none":
            self.p_bolt = dict(bolt_law(m["f_c"]), V_R=0.0, k_sc=0.0)
        t0 = time.time()
        self.asm = asm or assembly(self.design, self.n_y, self.n_l)
        self._mesh()
        self._sections(recalculate)
        self.t_build = time.time() - t0

    # -- mesh and dofs
    def _mesh(self):
        a = self.asm
        mem = a["members"]
        self.supports = a.get("supports") or [(a["y_min"], True), (a["y_max"], False)]
        self.load = a.get("load") or ("uniform",)
        self.L = self.supports[-1][0] - self.supports[0][0]
        self.y_mid = self.load[1] if self.load[0] == "point" else 0.5 * (self.supports[0][0] + self.supports[-1][0])
        brk = sorted({a["y_min"], a["y_max"], self.y_mid, *[y for y, _ in self.supports], *[m["y0"] for m in mem], *[m["y1"] for m in mem],
                      *[b["y"] for b in a["bolts"]]})
        pts = [brk[0]]
        for v in brk[1:]:
            if v - pts[-1] > 0.5:
                pts.append(v)
        nodes = [pts[0]]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            n = max(1, int(math.ceil((p1 - p0) / self.h_el)))
            nodes += list(p0 + (p1 - p0) * np.arange(1, n + 1) / n)
        self.y = np.array(nodes)
        ne = len(self.y) - 1
        snap = lambda v: int(np.argmin(np.abs(self.y - v)))      # noqa: E731
        self.i_mid = snap(self.y_mid)
        if self.mode == "bonded":                                # one member over the span, holding every module of each cut
            beams = [dict(y0=a["y_min"], y1=a["y_max"], parts=list(range(len(mem))), name="bonded")]
        else:
            beams = [dict(y0=m["y0"], y1=m["y1"], parts=[k], name=m["name"]) for k, m in enumerate(mem)]
        nd = 2 * len(self.y)
        for bm in beams:                                         # u at the grid nodes of the member and at the middle of its elements
            i0, i1 = snap(bm["y0"]), snap(bm["y1"])
            bm["i0"], bm["i1"] = i0, i1
            bm["u_node"] = {i: nd + k for k, i in enumerate(range(i0, i1 + 1))}
            nd += i1 - i0 + 1
            bm["u_mid"] = {e: nd + k for k, e in enumerate(range(i0, i1))}
            nd += i1 - i0
        self.beams, self.ndof, self.ne = beams, nd, ne
        self.fixed, rows = [], []
        for spec in self.supports:
            ys, hold = spec[0], spec[1]
            i = snap(ys)
            if hold in (True, False):                            # a roller (w) or a pin (w and u of the first member covering it)
                self.fixed.append(2 * i)
                if hold:
                    k = next(k for k, bm in enumerate(beams) if bm["i0"] <= i <= bm["i1"])
                    self.fixed.append(beams[k]["u_node"][i])
                continue
            # a support at its height z on the member k it bears on, holding the directions (n_y, n_z) of hold["dirs"] (derived here):
            # u_y = u_k + (z - z_ref) w', u_z = -w  ->  n_y (u_k + (z - z_ref) w') - n_z w = 0, a stiff spring
            k = next(kb for kb, bm in enumerate(beams) if bm["i0"] <= i <= bm["i1"] and set(hold["members"]) & set(bm["parts"]))
            for n_y, n_z in hold["dirs"]:
                rows.append({beams[k]["u_node"][i]: n_y, 2 * i + 1: n_y * (hold["z"] - Z_REF), 2 * i: -n_z})
        self.K_sup = None
        if rows:
            kp = 1e10                                            # N/mm, against element stiffnesses of 1e6 to 1e8
            r_, c_, v_ = [], [], []
            for row in rows:
                for da, va in row.items():
                    for db, vb_ in row.items():
                        r_.append(da); c_.append(db); v_.append(kp * va * vb_)
            self.K_sup = sp.coo_matrix((v_, (r_, c_)), shape=(nd, nd)).tocsr()
        self.bolt_dofs = []
        if self.mode != "bonded":
            for b in a["bolts"]:
                i = snap(b["y"])
                ka, kb = b["members"]
                self.bolt_dofs.append((beams[ka]["u_node"][i], beams[kb]["u_node"][i], b["c"]))
        # the load pattern: q = 1 N/mm along y (consistent nodal loads of the Hermite cubics) or F = 1 N at the load point
        f = np.zeros(nd)
        if self.load[0] == "point":
            f[2 * self.i_mid] = 1.0
        else:
            lo, hi = snap(self.supports[0][0]), snap(self.supports[-1][0])
            for e in range(lo, hi):
                l = self.y[e + 1] - self.y[e]
                f[[2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]] += [l / 2.0, l * l / 12.0, l / 2.0, -l * l / 12.0]
        self.f_ext = f

    # -- sections at the Gauss points
    def _cache_key(self):
        d = json.dumps(dict(design=self.design, n_y=self.n_y, n_l=self.n_l, h_el=self.h_el, n_z=self.n_z, A=self.m["A_warp"], tag=self.asm.get("tag")),
                       sort_keys=True)
        return hashlib.sha1(d.encode()).hexdigest()[:12]

    def _sections(self, recalculate):
        mem = self.asm["members"]
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"cuts_{self._cache_key()}.pkl"
        store = {}
        if path.exists() and not recalculate:
            store = pickle.loads(path.read_bytes())
        n_new = 0

        def member_cut(k, y):                                    # cuts of a member type are shared by its translated copies
            nonlocal n_new
            key = (mem[k]["key"], round(y - mem[k]["y0"], 2))
            if key not in store:
                store[key] = cut(mem[k]["solids"], y, self.n_z, self.m["A_warp"])
                n_new += 1
            return store[key]

        g = 1.0 / math.sqrt(3.0)
        pts = []                                                 # one entry per (element, Gauss point, member)
        zc, wc, oc, zr, ar, cr, orr = [], [], [], [], [], [], []
        for e in range(self.ne):
            ya, yb = self.y[e], self.y[e + 1]
            l = yb - ya
            for xi in (-g, g):
                s = 0.5 * (1.0 + xi)
                yg = ya + s * l
                for kb, bm in enumerate(self.beams):
                    if not (bm["i0"] <= e < bm["i1"]):
                        continue
                    fibres = [member_cut(k, yg) for k in bm["parts"] if mem[k]["y0"] < yg < mem[k]["y1"]]
                    fibres = [c for c in fibres if c is not None]
                    p = len(pts)
                    pts.append(dict(e=e, s=s, l=l, wt=0.5 * l, beam=kb, y=yg))
                    for c in fibres:
                        zc.append(c["zc"]); wc.append(c["wc"]); oc.append(np.full(len(c["zc"]), p))
                        zr.append(c["zr"]); ar.append(c["ar"]); cr.append(c["cr"]); orr.append(np.full(len(c["zr"]), p))
        if n_new:
            path.write_bytes(pickle.dumps(store))
        self.n_cuts_new = n_new
        self._finish_sections(pts, zc, wc, oc, zr, ar, cr, orr)

    def _finish_sections(self, pts, zc, wc, oc, zr, ar, cr, orr):
        """The flat fibre arrays, the B matrices of every point and the self-weight, from the points and their fibre lists."""
        cat = lambda v, dt=float: np.concatenate(v).astype(dt) if v else np.zeros(0, dt)   # noqa: E731
        self.pts = pts
        self.zc, self.wc, self.oc = cat(zc), cat(wc), cat(oc, int)
        self.zr, self.ar, self.cr, self.orr = cat(zr), cat(ar), cat(cr), cat(orr, int)
        # B matrices of every point: dofs [u_a, u_mid, u_b, w_a, th_a, w_b, th_b], strains [eps, k]
        P = len(pts)
        self.dofs = np.zeros((P, 7), int)
        self.G = np.zeros((P, 7, 2))
        self.wts = np.zeros(P)
        for p, q in enumerate(pts):
            e, s, l, bm = q["e"], q["s"], q["l"], self.beams[q["beam"]]
            self.dofs[p] = [bm["u_node"][e], bm["u_mid"][e], bm["u_node"][e + 1], 2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
            self.G[p, :3, 0] = [(4 * s - 3) / l, (4 - 8 * s) / l, (4 * s - 1) / l]
            self.G[p, 3:, 1] = [-(-6 + 12 * s) / l**2, -(-4 + 6 * s) / l, -(6 - 12 * s) / l**2, -(-2 + 6 * s) / l]   # k = -w''
            self.wts[p] = q["wt"]
        self.ypts = np.array([q["y"] for q in pts])
        self.f_g = np.zeros(self.ndof)                           # the self-weight rho g A(y), consistent nodal loads of the Hermite cubics
        if self.asm.get("rho"):
            A = np.bincount(self.oc, self.wc, minlength=P)
            for p, q in enumerate(pts):
                s, l, e = q["s"], q["l"], q["e"]
                Nh = np.array([1 - 3 * s**2 + 2 * s**3, l * (s - 2 * s**2 + s**3), 3 * s**2 - 2 * s**3, l * (-s**2 + s**3)])
                self.f_g[[2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]] += self.wts[p] * Nh * self.asm["rho"] * 9.81 * A[p]
        self.G_self = float(self.f_g[0:2 * len(self.y):2].sum())
        self.beam_of = np.array([q["beam"] for q in pts])
        r, c = np.meshgrid(np.arange(7), np.arange(7), indexing="ij")
        self._ri, self._ci = self.dofs[:, r.ravel()].ravel(), self.dofs[:, c.ravel()].ravel()

    # -- the sections' forces and tangent
    def section_state(self, eps, kap):
        """N, M about Z_REF and the tangent (dN/de, dN/dk, dM/dk) of every point for its (eps, k); the strains of its fibres."""
        m, P = self.m, len(self.pts)
        lev = Z_REF - self.zc
        e = eps[self.oc] + kap[self.oc] * lev
        s = mk.sigma_c(e, m)
        h = 1e-7
        et = (mk.sigma_c(e + h, m) - mk.sigma_c(e - h, m)) / (2 * h)
        et = np.where(np.abs(et) > 2.0 * m["E_c"], 0.0, et)       # the jumps of the law (crushing past eps_cu) carry no tangent
        levr = Z_REF - self.zr
        er = (eps[self.orr] + kap[self.orr] * levr) * self.cr**2
        sr = mk.sigma_r(er, m)
        etr = np.where((er > 0.0) & (sr > 0.0), m["E_r"], 0.0) * self.cr**2
        fr = self.ar * sr
        bc = lambda w, o: np.bincount(o, w, minlength=P)        # noqa: E731
        N = bc(s * self.wc, self.oc) + bc(fr, self.orr)
        M = bc(s * self.wc * lev, self.oc) + bc(fr * levr, self.orr)
        D11 = bc(et * self.wc, self.oc) + bc(self.ar * etr, self.orr)
        D12 = bc(et * self.wc * lev, self.oc) + bc(self.ar * etr * levr, self.orr)
        D22 = bc(et * self.wc * lev**2, self.oc) + bc(self.ar * etr * levr**2, self.orr)
        floor = 1e-6 * m["E_c"]                                  # a point with no fibres keeps a vanishing stiffness
        return N, M, D11 + floor, D12, D22 + floor * 1e2, e, er

    def assemble(self, x, failed):
        P = len(self.pts)
        xe = x[self.dofs]                                        # (P, 7)
        strains = np.einsum("pij,pi->pj", self.G, xe)
        N, M, D11, D12, D22, e, er = self.section_state(strains[:, 0], strains[:, 1])
        f = np.zeros(self.ndof)
        np.add.at(f, self.dofs.ravel(), (np.einsum("pij,pj->pi", self.G, np.c_[N, M]) * self.wts[:, None]).ravel())
        D = np.empty((P, 2, 2))
        D[:, 0, 0], D[:, 0, 1], D[:, 1, 0], D[:, 1, 1] = D11, D12, D12, D22
        Kp = np.einsum("pia,pab,pjb->pij", self.G, D, self.G) * self.wts[:, None, None]
        K = sp.coo_matrix((Kp.ravel(), (self._ri, self._ci)), shape=(self.ndof, self.ndof))
        slip = vb = None
        if self.bolt_dofs:
            ia, ib, cb = (np.array(v) for v in zip(*self.bolt_dofs))
            slip = cb * (x[ia] - x[ib])
            vb, dv = bolt_force(slip, self.p_bolt, failed)
            np.add.at(f, ia, cb * vb)
            np.add.at(f, ib, -cb * vb)
            k = cb * cb * dv
            Kb = sp.coo_matrix((np.r_[k, -k, -k, k], (np.r_[ia, ia, ib, ib], np.r_[ia, ib, ia, ib])), shape=K.shape)
            K = K + Kb
        for Kc in (getattr(self, "K_link", None), getattr(self, "K_sup", None)):   # linear springs: links (facet_beam), supports at a height
            if Kc is not None:
                f = f + Kc @ x
                K = K + Kc
        return f, K.tocsc(), dict(N=N, M=M, e=e, er=er, slip=slip, V=vb, strains=strains)

    # -- the bolts' share of the contact forces
    def vertical_forces(self, x):
        """R[k, i]: the vertical force member k takes at node i (its internal force at the w dof), for the state x."""
        strains = np.einsum("pij,pi->pj", self.G, x[self.dofs])
        N, M = self.section_state(strains[:, 0], strains[:, 1])[:2]
        fp = np.einsum("pij,pj->pi", self.G, np.c_[N, M]) * self.wts[:, None]
        R = np.zeros((len(self.beams), self.ndof))
        np.add.at(R, (np.repeat(self.beam_of, 4), self.dofs[:, 3:].ravel()), fp[:, 3:].ravel())
        return R[:, 0:2 * len(self.y):2]

    def wedge(self, x):
        """The bolts of each lap against the slope of its contact faces (derived here). A contact face with unit normal n, n_y != 0, that
        passes the vertical force P between two modules also pushes them apart along y by P |n_y| / |n_z|; the bolts of the lap hold it
        in shear. P is bounded by the vertical forces either module takes over the lap, P <= min_k sum_i |R_k,i|, so per bolt
        V_w <= |n_y| / |n_z| min_k sum_i |R_k,i| / n_b. The bolt axes are normal to the contact faces, so n = the axis u of the bolt."""
        if self.mode == "bonded":
            return []
        R = np.abs(self.vertical_forces(x))
        out = {}
        for b in self.asm["bolts"]:
            out.setdefault(tuple(sorted(b["members"])), []).append(b)
        res = []
        for (ka, kb), bs in sorted(out.items()):
            ma, mb = self.beams[ka], self.beams[kb]
            lo, hi = max(ma["y0"], mb["y0"]), min(ma["y1"], mb["y1"])
            sel = (self.y >= lo - 1e-6) & (self.y <= hi + 1e-6)
            P = min(R[ka, sel].sum(), R[kb, sel].sum())
            t = float(np.mean([abs(b["u"][1]) / abs(b["u"][2]) for b in bs]))
            v = t * P / len(bs)
            res.append(dict(pair=(ma["name"], mb["name"]), y0=lo, y1=hi, n_b=len(bs), P=P, slope=t, V_w=v, util=v / self.p_bolt.get("V_R", np.inf)
                            if self.p_bolt.get("V_R") else np.nan))
        return res

    # -- the load path
    def solve(self, w_max=None, dw=0.25, tol=1e-5, max_it=40, verbose=False, line_search=False):
        """Displacement control of w at mid-span from 0 to w_max (L/20); returns the curve and the states of the first events and the peak."""
        t0 = time.time()
        w_max = w_max or self.L / 20.0
        m = self.m
        nb = len(self.bolt_dofs)
        failed = np.zeros(nb, bool)
        rows = np.setdiff1d(np.arange(self.ndof), self.fixed)
        wc = 2 * self.i_mid
        cols = rows[rows != wc]
        x, lam = np.zeros(self.ndof), 0.0
        out = dict(w=[0.0], q=[0.0], slip=[np.zeros(nb)], V=[np.zeros(nb)], roving=[0.0], crush=[0.0], iters=[])
        first = {}
        peak = prev = None
        e_ru, step = m["f_ru"] / m["E_r"], dw
        fn = np.linalg.norm(self.f_ext[rows])
        while x[wc] < w_max - 1e-9:
            ok = False
            f0, K0, _ = self.assemble(x, failed)
            J0 = sp.hstack([K0[rows][:, cols], sp.csc_matrix(-self.f_ext[rows][:, None])]).tocsc()
            for _ in range(8):
                target = x[wc] + step
                xt, lt = x.copy(), lam                            # tangent predictor: the increment step of w at mid-span moves all
                d = spl.spsolve(J0, -(f0 - lam * self.f_ext - self.f_g)[rows] - K0[rows][:, [wc]].toarray().ravel() * step)
                xt[cols] += d[:-1]
                lt += d[-1]
                xt[wc] = target
                for it in range(max_it):
                    f, K, st = self.assemble(xt, failed)
                    r = f - lt * self.f_ext - self.f_g
                    if np.linalg.norm(r[rows]) <= max(tol * (abs(lt) * fn + np.abs(self.f_g[0:2 * len(self.y):2]).sum()), 0.1) and it > 0:    # 0.1 N: the round-off floor of f_int
                        ok = True
                        break
                    J = sp.hstack([K[rows][:, cols], sp.csc_matrix(-self.f_ext[rows][:, None])]).tocsc()
                    try:
                        d = spl.spsolve(J, -r[rows])
                    except Exception:
                        break
                    if not np.all(np.isfinite(d)):
                        break
                    r0 = np.linalg.norm(r[rows])                # backtracking line search: shorten the correction until the
                    for alpha in (1.0, 0.5, 0.25, 0.125):       # residual falls (the laws have kinks where Newton jumps)
                        xa, la = xt.copy(), lt + alpha * d[-1]
                        xa[cols] += alpha * d[:-1]
                        if alpha == 0.125 or not line_search:
                            break
                        fa = self.assemble(xa, failed)[0]
                        if np.linalg.norm((fa - la * self.f_ext - self.f_g)[rows]) < r0:
                            break
                    xt, lt = xa, la
                if ok:
                    break
                step *= 0.5
                if step < 1e-3:
                    break
            if not ok:
                out["stop"] = "no equilibrium past w = %.3f mm (a softening snap-back)" % x[wc]
                break
            x, lam = xt, lt
            if st["slip"] is not None:
                failed |= np.abs(st["slip"]) - self.p_bolt.get("g", 0.0) > self.p_bolt.get("s_u", np.inf)
            rov = float(st["er"].max() / e_ru) if len(st["er"]) else 0.0
            cru = float(max(0.0, -st["e"].min()) / m["eps_cu"])
            out["w"].append(float(x[wc])); out["q"].append(float(lam)); out["iters"].append(it)
            out["slip"].append(np.zeros(nb) if st["slip"] is None else st["slip"].copy())
            out["V"].append(np.zeros(nb) if st["V"] is None else st["V"].copy())
            out["roving"].append(rov); out["crush"].append(cru)
            state = dict(x=x.copy(), q=lam, w=float(x[wc]), N=st["N"], M=st["M"], strains=st["strains"], slip=st["slip"], V=st["V"],
                         failed=failed.copy(), i=len(out["q"]) - 1)
            for kind, hit in (("rovings", rov > 1.0), ("concrete", cru > 1.0), ("bolt", bool(failed.any()))):
                if hit and kind not in first:                     # the state before the step that passed the limit, as in M-k
                    first[kind] = dict(prev if prev is not None else state, w_event=float(x[wc]))
            if not first and (peak is None or lam > peak["q"]):  # the capacity: the largest load before the first event
                peak = state
            prev = state
            if first and len(out["q"]) - 1 - min(v["i"] for v in first.values()) > 12:
                out["stop"] = "12 steps past the first event"
                break
            if verbose:
                print(f"w {x[wc]:8.3f}  q {lam:8.4f} N/mm  it {it}  roving {rov:.2f}  crush {cru:.2f}")
            if peak is not None and lam < 0.6 * peak["q"] and len(out["q"]) > 5:
                out["stop"] = "the load fell below 60 % of its peak"
                break
            if it < 6:
                step = min(step * 1.5, 4 * dw)
        out.setdefault("stop", "w_max reached")
        for k in ("w", "q", "roving", "crush"):
            out[k] = np.asarray(out[k])
        out["slip"], out["V"] = np.array(out["slip"]), np.array(out["V"])
        out["peak"], out["first"] = peak, first
        out["t_solve"] = time.time() - t0
        return out

    # -- the load path past a load drop
    def solve_arc(self, w_max=None, dw0=0.1, tol=1e-5, max_it=30, max_steps=600, verbose=False):
        """Arc-length control [Crisfield 1981, cylindrical form]: load factor and displacements advance together with |dx| = dl, so the
        curve follows a drop of the load after cracking (displacement control stops there). The root of the constraint is the one whose
        increment keeps the direction of the step before. The self-weight is applied first, at lambda = 0. Same output as solve()."""
        t0 = time.time()
        w_max = w_max or self.L / 20.0
        m = self.m
        nb = len(self.bolt_dofs)
        failed = np.zeros(nb, bool)
        free = np.setdiff1d(np.arange(self.ndof), self.fixed)
        wc = 2 * self.i_mid
        fn = np.linalg.norm(self.f_ext[free])
        x, lam = np.zeros(self.ndof), 0.0
        for _ in range(max_it):                                  # the self-weight, lambda = 0
            f, K, st = self.assemble(x, failed)
            r = (f - self.f_g)[free]
            if np.linalg.norm(r) <= max(tol * np.linalg.norm(self.f_g[free]), 1e-3):
                break
            x[free] += spl.spsolve(K[free][:, free].tocsc(), -r)
        out = dict(w=[float(x[wc])], q=[0.0], slip=[np.zeros(nb)], V=[np.zeros(nb)], roving=[0.0], crush=[0.0], iters=[])
        first, peak, prev = {}, None, None
        e_ru = m["f_ru"] / m["E_r"]
        K0 = self.assemble(x, failed)[1][free][:, free].tocsc()
        d_f = spl.spsolve(K0, self.f_ext[free])
        dl = abs(dw0 / d_f[np.searchsorted(free, wc)]) * np.linalg.norm(d_f)
        dl_min, dl_max = dl * 1e-3, dl * 20.0
        dx_prev = d_f / np.linalg.norm(d_f)
        n_fail = 0
        for step in range(max_steps):
            ok = False
            while not ok:
                Dx, Dl = np.zeros(len(free)), 0.0
                xt, lt = x.copy(), lam
                for it in range(max_it):
                    f, K, st = self.assemble(xt, failed)
                    r = (f - lt * self.f_ext - self.f_g)[free]
                    if it > 0 and np.linalg.norm(r) <= max(tol * (abs(lt) * fn + np.abs(self.f_g[0:2 * len(self.y):2]).sum()), 0.1):
                        ok = True
                        break
                    try:
                        lu = spl.splu(K[free][:, free].tocsc())
                    except Exception:
                        break
                    d_r, d_f = lu.solve(-r), lu.solve(self.f_ext[free])
                    a = d_f @ d_f
                    b = 2.0 * d_f @ (Dx + d_r)
                    c = (Dx + d_r) @ (Dx + d_r) - dl * dl
                    disc = b * b - 4 * a * c
                    if disc < 0.0 or not np.isfinite(disc):
                        break
                    roots = [(-b + sq) / (2 * a) for sq in (math.sqrt(disc), -math.sqrt(disc))]
                    ref = Dx if it > 0 else dx_prev
                    dlam = max(roots, key=lambda q: (Dx + d_r + q * d_f) @ ref)
                    Dx = Dx + d_r + dlam * d_f
                    Dl += dlam
                    xt[free] = x[free] + Dx
                    lt = lam + Dl
                if not ok:
                    dl *= 0.5
                    n_fail += 1
                    if dl < dl_min:
                        break
            if not ok:
                out["stop"] = "the arc-length step fell below %.1e of the first (w = %.3f mm)" % (dl_min / dl_max * 20, x[wc])
                break
            dx_prev = xt[free] - x[free]
            x, lam = xt, lt
            if st["slip"] is not None:
                failed |= np.abs(st["slip"]) - self.p_bolt.get("g", 0.0) > self.p_bolt.get("s_u", np.inf)
            rov = float(st["er"].max() / e_ru) if len(st["er"]) else 0.0
            cru = float(max(0.0, -st["e"].min()) / m["eps_cu"])
            out["w"].append(float(x[wc])); out["q"].append(float(lam)); out["iters"].append(it)
            out["slip"].append(np.zeros(nb) if st["slip"] is None else st["slip"].copy())
            out["V"].append(np.zeros(nb) if st["V"] is None else st["V"].copy())
            out["roving"].append(rov); out["crush"].append(cru)
            state = dict(x=x.copy(), q=lam, w=float(x[wc]), N=st["N"], M=st["M"], strains=st["strains"], slip=st["slip"], V=st["V"],
                         failed=failed.copy(), i=len(out["q"]) - 1)
            for kind, hit in (("rovings", rov > 1.0), ("concrete", cru > 1.0), ("bolt", bool(failed.any()))):
                if hit and kind not in first:
                    first[kind] = dict(prev if prev is not None else state, w_event=float(x[wc]))
            if not first and (peak is None or lam > peak["q"]):
                peak = state
            prev = state
            if verbose:
                print(f"step {step:3d}  w {x[wc]:8.3f}  q {lam:9.3f}  it {it}  dl {dl:.3g}  roving {rov:.2f}  crush {cru:.2f}")
            if x[wc] >= w_max:
                out["stop"] = "w_max reached"
                break
            top = max(out["q"])
            if first and lam < 0.6 * top:
                out["stop"] = "the load fell below 60 % of its largest value after the first event"
                break
            dl = min(max(dl * min(2.0, math.sqrt(6.0 / max(it, 1))), dl_min), dl_max)
        out.setdefault("stop", "max_steps reached")
        for k in ("w", "q", "roving", "crush"):
            out[k] = np.asarray(out[k])
        out["slip"], out["V"] = np.array(out["slip"]), np.array(out["V"])
        out["peak"], out["first"] = peak, first
        out["t_solve"] = time.time() - t0
        out["n_fail"] = n_fail
        return out

    # -- summary
    def summary(self, res):
        pk = res["peak"]
        q = pk["q"]
        events = sorted(((v["w_event"], k) for k, v in res["first"].items()))
        return dict(mode=self.mode, L=self.L, width=self.asm["width"], q_R=q, q_R_kNm2=q / self.asm["width"] * 1e3,
                    M_R_mid=q * self.L**2 / 8.0 * 1e-6, w_R=pk["w"], first=events[0][1] if events else None,
                    events=[(k, w) for w, k in events], V_max=float(np.abs(res["V"]).max()) if res["V"].size else 0.0,
                    V_R=self.p_bolt.get("V_R"), stop=res["stop"], t_build=self.t_build, t_solve=res["t_solve"])


# ------------------------------------------------------------------------------------------------------------------ runs, cached
def run(case, design=None, n_y=3, n_l=1, recalculate=False, **kw):
    """One cached case: "bonded", "rigid" (linear bolts 1e6 N/mm), "law" (bolt_law, g 0), "clearance" (g 4 mm), "none"."""
    m = kw.pop("m", mk.LC3)
    p = None
    mode = {"bonded": "bonded", "none": "none"}.get(case, "bolted")
    if case == "rigid":
        p = dict(k_rigid=1e6)
    elif case == "law":
        p = bolt_law(m["f_c"])
    elif case == "clearance":
        p = bolt_law(m["f_c"], g=4.0)
    key = hashlib.sha1(json.dumps(dict(v=VERSION, case=case, design=design or wb20_design(), n_y=n_y, n_l=n_l, p=p, m=m, kw=kw), sort_keys=True,
                                  default=str).encode()).hexdigest()[:12]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"run_{case}_{key}.pkl"
    if path.exists() and not recalculate:
        return pickle.loads(path.read_bytes())
    bb = BoltedBeam(design, n_y=n_y, n_l=n_l, m=m, mode=mode, p_bolt=p, recalculate=recalculate, **kw)
    res = bb.solve()
    keep = dict(case=case, summary=bb.summary(res), res=res, y=bb.y, ypts=bb.ypts, beam_of=bb.beam_of,
                beams=[dict(name=b["name"], y0=b["y0"], y1=b["y1"]) for b in bb.beams],
                members=[dict(name=mm["name"], y0=mm["y0"], y1=mm["y1"]) for mm in bb.asm["members"]],
                bolts=[dict(y=b["y"], z=float(b["interface"][2]), x=float(b["interface"][0]), members=b["members"], c=b["c"]) for b in bb.asm["bolts"]],
                wedge=bb.wedge(res["peak"]["x"]), p_bolt=bb.p_bolt, L=bb.L, y_min=bb.asm["y_min"], y_max=bb.asm["y_max"], width=bb.asm["width"],
                z_min=bb.asm["z_min"], z_max=bb.asm["z_max"])
    path.write_bytes(pickle.dumps(keep))
    return keep


def wb10_supports(asm, kind="roller"):
    """The supports of the WB1.0 assembly for the beam: "roller" (w at both lines, u pinned at the first, the FE run's), "n" (each line
    holds the direction n of its facet at its height: a frictionless plate normal to the outer trapezoid, the test's bearing plates),
    "fix" (each line holds u_y and u_z at its height: the plate welded and the facet held on it)."""
    if kind == "roller":
        return asm["supports"]
    by = {s["index"]: s for s in asm["solids"]}
    of = {i: k for k, m in enumerate(asm["members"]) for i in m["ids"]}
    out = {}
    for line in asm["support_lines"]:
        y = round(float(line["line"][0][1]), 2)
        n = np.asarray(by[int(line["module"])]["normals"][int(line["facet"])], float)
        n_yz = n[1:] / np.linalg.norm(n[1:])
        dirs = [tuple(n_yz)] if kind == "n" else [(1.0, 0.0), (0.0, 1.0)]
        e = out.setdefault(y, dict(z=float(line["line"][0][2]), dirs=dirs, members=set()))
        e["members"].add(of[int(line["module"])])
    sup = [(y, dict(e, members=sorted(e["members"]))) for y, e in sorted(out.items())]
    if kind == "n":                                              # two sliding supports leave the beam a mechanism: the symmetry plane of the
        y_c = float(asm["load"][1])                               # load (the quarter's u_y = 0 at y_c) holds u at midspan
        at = sorted(k for k, m in enumerate(asm["members"]) if m["y0"] < y_c < m["y1"])
        sup.append((y_c, dict(z=Z_REF, dirs=[(1.0, 0.0)], members=at, symmetry=True)))
    return sorted(sup, key=lambda t: t[0])


def run_wb10(case="law", n_layers=2, recalculate=False, supports="roller", **kw):
    """One cached case of the WB1.0 2 x 2 assembly as tested: line supports 1500 apart, line load at midspan (y_c), self-weight, the
    material of the FE run (wb10_material). case: "bonded", "rigid", "law" (bolt_law, f_c of the run, t the plate along the axis, g 0
    as the FE's holes), "clearance" (g 1.15 mm: the measured holes d 12.3 for M10), "none"."""
    fe = wb10_case()
    m = wb10_material(fe)
    key = hashlib.sha1(json.dumps(dict(v=VERSION, case=case, n_layers=n_layers, m=m, kw=kw, **({} if supports == "roller" else dict(supports=supports))),
                                  sort_keys=True, default=str).encode()).hexdigest()[:12]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"wb10_{case}_nl{n_layers}{'' if supports == 'roller' else '_' + supports}_{key}.pkl"
    if path.exists() and not recalculate:
        return pickle.loads(path.read_bytes())
    asm = wb10_assembly(n_layers, fe)
    asm["supports"] = wb10_supports(asm, supports)
    t = min(min(b["t_ref"], b["t_new"]) for b in asm["bolts"])
    p = {"rigid": dict(k_rigid=1e6), "law": bolt_law(m["f_c"], t=t), "clearance": bolt_law(m["f_c"], t=t, g=1.15)}.get(case)
    mode = {"bonded": "bonded", "none": "none"}.get(case, "bolted")
    bb = BoltedBeam(fe["parameters"], m=m, mode=mode, p_bolt=p, asm=asm, recalculate=recalculate, **kw)
    res = bb.solve(w_max=kw.get("w_max", 90.0)) if False else bb.solve(w_max=90.0, dw=0.25)
    keep = dict(case=case, n_layers=n_layers, summary=bb.summary(res), res=res, y=bb.y, ypts=bb.ypts, beam_of=bb.beam_of,
                beams=[dict(name=b["name"], y0=b["y0"], y1=b["y1"]) for b in bb.beams],
                members=[dict(name=mm["name"], y0=mm["y0"], y1=mm["y1"]) for mm in bb.asm["members"]],
                bolts=[dict(y=b["y"], z=float(b["interface"][2]), x=float(b["interface"][0]), members=b["members"], c=b["c"]) for b in bb.asm["bolts"]],
                wedge=bb.wedge(res["peak"]["x"]), p_bolt=bb.p_bolt, L=bb.L, supports=bb.supports, load=bb.load, G_self=bb.G_self,
                y_min=bb.asm["y_min"], y_max=bb.asm["y_max"], width=bb.asm["width"], z_min=bb.asm["z_min"], z_max=bb.asm["z_max"], m=m)
    path.write_bytes(pickle.dumps(keep))
    return keep
