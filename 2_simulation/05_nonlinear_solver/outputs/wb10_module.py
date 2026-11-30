"""The WB1.0 module in the test of a single module: Cementitious2 and M7 of this solver on the model of the ATENA run, against that
run and against the tests (user, 13 Nov 2026: "run a simulation with Cem2 and M7 compare with the WB1.0 ATENA, and also compare
with the experimental data ... plot the f-w curve of all 4").

The model is the deck WB1.0/wb_module.gid/AtenaCalculation/wb_module.inp as it stands, read by deck():
  mesh      its 11 108 ten-node tetrahedra on 22 797 nodes (the module a 250, b 403.75, c 161.25, e_x 71.5, h 15 with the web in the
            central valley; the other 17 368 nodes of the deck are the joints of the rovings), the nodes of an element reordered
            from GiD's to this solver's;
  rovings   its 859 polylines through the macro joints, 0.67 mm2 (reinf_x) and 1.85 mm2 (reinf_y), E_r 123 880 MPa, rupture at
            1150 MPa, cut into pieces of 10 mm and embedded;
  supports  u_x = u_y = 0 at the two nodes (+-71.5, 0, 0), and the 70 nodes of the two lines y = +-286.4 (z = 101.3, x = -259.6 to
            259.6) on inclined rollers, u_z = -+0.2965 u_y: each node slides on a plane at 16.5 degrees to the horizontal that rises
            outwards (SUPPORT COMPLEX of the deck). The facet of the module lies at 19.4 degrees there, so the plane is not the facet;
  load      u_z = -12 mm on the 69 nodes of the line y = 0 from x = -350 to 350, in 30 steps of 0.4 mm in ATENA and in 120 steps of 0.1 mm here;
  F, w      the sum of the vertical reactions of the 69 nodes, and u_z of the node A (-71.5, 0, 0), as the monitors of the deck.
The concrete is the deck's E 24 000, nu 0.2, f_t 2.03, f_c 68.2 MPa, G_F 0.142 N/mm. The laws (law_of):
  c2   Cementitious2 with every constant of the deck (w_d 0.5 mm, f_c0 4.27 MPa, eps_cp 1.72 per mille, FC_REDUCTION 0.8, fixed
       cracks), the element size projected into the crack direction as the band: the law of the ATENA run. The rule that a point
       past f_c0 / E in compression loses its tensile strength is off: with f_c0 = 2.1 f_t it acts at 0.18 per mille and the run
       has no step in equilibrium (the first 11 steps kept in outputs/wb10_module/c2_crush_rule.json).
  m7   M7 with k1, c17, h0 fitted so that the point has f_t, f_c and G_F at the band of every element (module_calibration.m7_band,
       docs/material_equivalence.md), interpolated between the smallest band, the mean band and the largest band the fit reaches.
       M7 does not reach G_F 0.142 N/mm with f_t 2.03 MPa at the largest element, 30.6 mm; the elements above the last knot keep
       its constants. Its compression is M7's own: with these constants the point reaches f_c at 15 per mille.
  c2e  Cementitious2 as the app pairs it with that M7 (fesolver.nlrun.laws_of): its compression fitted to M7's, ATENA's rules off.
The solver settings are those of the app: ATENA's implicit stress update, 4 Gauss points, the secant matrix every iteration, 5 %
residual, 40 iterations. A step that does not converge is halved up to twice; when the quarter step fails too the step is taken in
one increment and its best iterate kept (nonlinear.solve, substep). The runs in ATENA's 30 steps are kept as <law>_30steps.json.

    python outputs/wb10_module.py c2            # one run, outputs/wb10_module/c2.json (written step by step)
    python outputs/wb10_module.py m7
    python outputs/wb10_module.py c2 30         # the run in ATENA's 30 steps, no halving: c2_30steps.json
Every run keeps the state of each step for the 3-D view of the app (fesolver/wb10view.py, the page /wb10 of python -m fesolver.app):
simulations/wb10_module/<run>/mesh.npz (the skin, the edges, the roving pieces, written by view_mesh) and step_<s>.npz (the
displacements, the fields of FIELDS at the nodes, the strain and the rupture of every roving piece).
run(recalculate) starts the runs that are missing, both at once. atena(): the monitors of the deck. tests(): WB1, WB2, WB3
(specimens WB301, WB303, WB304 of the series FOLD-S-24), F the load cell KMD1 and w the LVDT at midspan, the unloading cycles
removed as in 90_Papers/01_JP_Design/nc_review/make_module_test_curves.py. plot(): F-w of the four, and the table of the peaks.
view(run): the 3-D view of the saved steps in the notebook, the page /wb10 of the app."""
import json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "wb10_module"
DECK = ROOT / "WB1.0" / "wb_module.gid" / "AtenaCalculation"
TESTS = ROOT.parent / "90_Papers" / "01_JP_Design" / "nc_review" / "module_tests"
VIEW = ROOT / "simulations" / "wb10_module"                      # the states of the steps for the 3-D view; simulations/ is not in git
#: the fields kept at the nodes for every step, as fesolver.nlrun keeps them for the runs of the app: (unit, signed, label)
FIELDS = dict(w_cr=("mm", False, "crack opening"), sigma_1=("MPa", True, "largest principal stress σ₁"), sigma_3=("MPa", True, "smallest principal stress σ₃"),
              eps_1=("‰", True, "largest principal strain ε₁"), eps_3=("‰", True, "smallest principal strain ε₃"))
SPECIMENS = {"WB1": "WB301", "WB2": "WB303", "WB3": "WB304"}
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
NAME = dict(m7="M7", c2="Cementitious2", c2e="Cementitious2, compression of M7")
COLS = dict(m7="#00838f", c2="#ef6c00", c2e="#ef6c00")
N_STEPS, SUBSTEP, MAX_ITER, TOL, PIECE = 120, 2, 40, 5e-2, 10.0   # 120 steps of 0.1 mm, a step that does not converge halved up to twice (user, 13 Nov 2026:
                                                                  # "add more load steps, so you stay in the 5% range"); the runs in ATENA's 30 steps: <law>_30steps.json


def hms(sec):
    sec = int(round(sec)); return "%dh%02dm%02ds" % (sec // 3600, sec % 3600 // 60, sec % 60)


# --------------------------------------------------------------------------------------------- the deck
def deck():
    """The model of the ATENA task in mm, N, MPa: nodes X, tets (this solver's node order, positive volumes), bars [(p0, p1, area,
    kind)], material and rovings, fixed dofs, rollers [(node, c)] with u_z = c u_y, the loaded nodes with their u_z, the node A."""
    L = (DECK / "wb_module.inp").read_text(errors="ignore").splitlines()
    num = lambda s: float(s.replace("D", "E"))                                    # noqa: E731

    def block(i0, width):
        rows = []
        for l in L[i0:]:
            p = l.split()
            if l.strip().startswith("//") or not p:
                if rows:
                    break
                continue
            if len(p) != width or not p[0].isdigit():
                break
            rows.append(p)
        return rows

    i = next(k for k, l in enumerate(L) if l.startswith("JOINT COORDINATES"))
    X = 1e3 * np.array([[num(v) for v in p[1:]] for p in block(i + 1, 4)])
    i = next(k for k, l in enumerate(L) if "ELEMENT INCIDENCES" in l)
    T = np.array([[int(v) for v in p[1:]] for p in block(i + 1, 11)]) - 1
    tets, X, moved = _reorder(X, T)
    mat = {}
    i = next(k for k, l in enumerate(L) if 'TYPE "CC3DNonLinCementitious2"' in l)
    for l in L[i + 1:i + 20]:
        p = l.split()
        if len(p) == 2 and p[0] in ("E", "MU", "FT", "FC", "GF", "WD", "EXC", "BETA", "FC0", "EPS_CP", "FC_REDUCTION", "FIXED"):
            mat[p[0]] = num(p[1])
    area = {int(m.group(1)): 1e6 * num(m.group(2)) for m in re.finditer(r'GEOMETRY ID\s+(\d+)\s*\n\s*NAME "[^"]*"\s*\n\s*TYPE "Truss"\s*\n\s*AREA\s+(\S+)', "\n".join(L[:200]))}
    k = next(k for k, l in enumerate(L[:200]) if 'TYPE "CCReinforcement"' in l)
    E_r = next(num(l.split()[1]) for l in L[k + 1:k + 4] if l.split()[:1] == ["E"])
    k = next(k for k, l in enumerate(L[:200]) if "CCMultiLinearFunction" in l)
    xs, ys = [num(v) for v in L[k + 1].split()[1:]], [num(v) for v in L[k + 2].split()[1:]]
    i = next(k for k, l in enumerate(L) if l.startswith("MACRO_JOINT COORDINATES"))
    J = {int(p[0]): 1e3 * np.array([num(v) for v in p[1:]]) for p in block(i + 1, 4)}
    bars, geo = [], None
    for l in L[i:]:
        m = re.search(r"ELEMENT GROUP ID\s+\d+\s+/\*\s*(\w+)\s*\*/.*GEOMETRY\s+(\d+)", l)
        if m:
            geo = (m.group(1), int(m.group(2)))
        m = re.search(r"THROUGH NODES\s+([\d ]+)", l)
        if m:
            ids = [int(v) for v in m.group(1).split()]
            bars += [(J[a], J[b], area[geo[1]], geo[0]) for a, b in zip(ids[:-1], ids[1:])]
    fixed, rollers, load = [], [], {}
    for l in L:
        m = re.match(r"SUPPORT SIMPLE node\s+(\d+)\s+dof\s+(\d+).*VALUE\s+(\S+)", l)
        if m:
            n, d, v = int(m.group(1)) - 1, int(m.group(2)) - 1, num(m.group(3))
            if v == 0.0:
                fixed.append(3 * n + d)
            else:
                assert d == 2
                load[n] = 1e3 * v
        m = re.match(r"SUPPORT COMPLEX master node\s+(\d+)\s+DOF\s+2\s+\*\s+(\S+)\s+slave node\s+(\d+)\s+dof\s+3\s+VALUE\s+0", l)
        if m:
            assert m.group(1) == m.group(3)
            rollers.append((int(m.group(1)) - 1, num(m.group(2))))
    A = int(next(re.search(r"NODE AT (\d+)", l).group(1) for l in L if 'Output Name "A_' in l)) - 1
    used = np.unique(tets)                                                         # the nodes of the concrete: the deck lists the joints of the rovings among its nodes
    new = -np.ones(len(X), int); new[used] = np.arange(len(used))
    X, tets = X[used], new[tets]
    fixed = [3 * int(new[d // 3]) + d % 3 for d in fixed]; rollers = [(int(new[p]), cf) for p, cf in rollers]; load = {int(new[p]): v for p, v in load.items()}; A = int(new[A])
    if min([d // 3 for d in fixed] + [p for p, _ in rollers] + list(load) + [A]) < 0:
        raise ValueError("a support, a loaded node or the monitor of the deck is not a node of the concrete")
    steps = int(next(re.search(r"Interval# 1:\s*(\d+)", l).group(1) for l in L if "Total of steps in Interval# 1" in l))
    return dict(X=X, tets=tets, bars=bars, fixed=fixed, rollers=rollers, load=load, A=A, steps=steps, moved=moved,
                concrete=dict(E=mat["E"], nu=mat["MU"], f_t=mat["FT"], f_c=-mat["FC"], G_F=1e3 * mat["GF"], deck=mat),
                rovings=dict(E_r=E_r, f_ru=max(ys), eps_ru=xs[1], area=area))


def _reorder(X, T):
    """The ten nodes of every element in this solver's order (fesolver.elements.MID), found from the coordinates: the node next to
    the middle of the edge (a, b) for every pair of MID; an element of negative volume is flipped (fesolver.mesh._FLIP). The
    element of this solver has straight edges, and GiD left some mid-edge nodes beside the middle of their edge (211 edges, by up
    to 1.5 mm, the others within the 0.01 mm the deck is written to): those nodes are put on the middle. Returns the elements, the
    nodes and (number of nodes moved, largest move)."""
    from fesolver.elements import MID
    from fesolver.mesh import _FLIP, _tet_volumes
    c = X[T[:, :4]]; m = X[T[:, 4:]]
    out = T.copy(); X = X.copy(); far = 0.0; moved = set()
    for k, (a, b) in enumerate(MID):
        mid = 0.5 * (c[:, a] + c[:, b])
        d = np.linalg.norm(m - mid[:, None, :], axis=2)                                   # (T, 6): which mid node sits on this edge
        j = d.argmin(axis=1); dj = d[np.arange(len(T)), j]
        if np.any(dj > 0.25 * np.linalg.norm(c[:, a] - c[:, b], axis=1)):
            raise ValueError("the elements of the deck are not ten-node tetrahedra with the corners first")
        out[:, 4 + k] = T[np.arange(len(T)), 4 + j]
        off = dj > 0.02
        X[out[off, 4 + k]] = mid[off]; moved.update(out[off, 4 + k].tolist()); far = max(far, float(dj.max()))
    if not all(len(set(r)) == 10 for r in out):
        raise ValueError("a mid-edge node of the deck was taken for two edges")
    neg = _tet_volumes(X, out) < 0
    out[neg] = out[neg][:, _FLIP]
    return out, X, (len(moved), far)


def atena():
    """F [kN] against w [mm] of the ATENA run from its monitors: the reaction of the load line, the deflection of the node A."""
    txt = (DECK / "monitors.csv").read_text(errors="ignore")

    def table(name):
        blk = txt[txt.index("MONITOR_SET_2_" + name):]
        rows = []
        for l in blk.splitlines()[1:]:
            p = [v.strip() for v in l.split(";")]
            if len(p) < 4 or not p[0].isdigit():
                if rows:
                    break
                continue
            rows.append(float(p[3]) if p[3] not in ("NaN", "---") else 0.0)
        return np.array(rows)
    F, w = -1e3 * table("REACTION_REACTIONS_DIR_ALL"), -1e3 * table("A_")          # MN -> kN, m -> mm; the first row is the state before the load
    n = min(len(F), len(w))
    return dict(w=w[1:n], F=F[1:n])


def tests():
    """{name: (w [mm], F [kN], index of F_R)} of WB1, WB2, WB3: KMD1 against the LVDT at midspan, up to the failure, the unloading
    cycles and the load drops before the maximum removed (make_module_test_curves.py: read, without_unloading)."""
    import pandas as pd
    out = {}
    for name, spec in SPECIMENS.items():
        df = pd.read_csv(TESTS / (spec + ".txt"), sep="\t", decimal=",", index_col=False, encoding="latin-1")
        F, w = df["KMD1 [kN]"].to_numpy(), df["V_Mitte [mm]"].to_numpy()
        i_R = int(np.argmax(F)); after = np.nonzero(F[i_R:] < 0.5 * F[i_R])[0]
        end = i_R + int(after[0]) if len(after) else len(F)
        F, w = F[:end].copy(), w[:end].copy()
        while True:
            M = np.maximum.accumulate(F)
            low = np.nonzero((M > 2.0) & (F < M - 1.0) & (np.arange(len(F)) < i_R))[0]
            if not len(low):
                break
            k = int(low[0]); i_u = int(np.argmax(F[:k])); i_j = k + int(np.nonzero(F[k:] >= F[i_u])[0][0])
            dw = w[i_j] - w[i_u] if F[i_u:i_j + 1].min() < 0.5 * F[i_u] else 0.0           # an unloading is shifted, a load drop bridged
            F = np.concatenate([F[:i_u + 1], F[i_j + 1:]]); w = np.concatenate([w[:i_u + 1], w[i_j + 1:] - dw]); i_R -= i_j - i_u
        out[name] = (w, F, i_R)
    return out


# --------------------------------------------------------------------------------------------- the runs
def law_of(law, D, tick=lambda p, m: None):
    """The material of a run on the deck's mesh, the strain at its compressive peak, and what it was built from."""
    from fesolver import microplane as mpl, nlrun, nonlinear as nl
    from fesolver.cementitious2 import Cementitious2
    c = D["concrete"]; d = c["deck"]; X, tets = D["X"], D["tets"]
    if law == "c2":
        mat = Cementitious2(E=c["E"], nu=c["nu"], ft=c["f_t"], fc=-c["f_c"], Gf=c["G_F"], wd=1e3 * d["WD"], fc0=d["FC0"], eps_cp=d["EPS_CP"], e_ecc=d["EXC"],
                            beta=d["BETA"], fc_red=d["FC_REDUCTION"], crush_kills_tension=False)
        # crush_kills_tension off: the rule takes the tensile strength of a point whose compressive strain passed f_c0 / E. The deck
        # has f_c0 = 2.1 f_t = 4.27 MPa, so the rule would act at 0.18 per mille of compression, all over the compressed side, and the
        # run with it has no step in equilibrium (residual 44 to 94 %, c2_crush_rule.json). ATENA converges on this deck.
        return mat, c["f_c"] / c["E"] - d["EPS_CP"], dict(constants="the deck's", w_d=-1e3 * d["WD"], f_c0=-d["FC0"], eps_cp=-d["EPS_CP"], fc_red=d["FC_REDUCTION"], band="projected",
                                                           crush_kills_tension=False)
    if law == "c2e":
        mat, e1 = nlrun.laws_of(dict(law="c2", E=c["E"], nu=c["nu"], f_t=c["f_t"], f_c=c["f_c"], G_F=c["G_F"]), X, tets, tick)
        return mat, e1, dict(constants="compression equivalent to M7 at the mean band", w_d=-mat.wd, f_c0=-mat.fc0, eps_cp=-mat.eps_cp, fc_red=mat.fc_red, crush_kills_tension=mat.crush_kills_tension, band="volume")
    import module_calibration as mc
    Lt = nl.element_bands(X, tets); r1 = lambda v: round(float(v), 1)                # noqa: E731
    tick(0, "fitting the constants of M7 at the bands of this mesh (%.1f to %.1f mm)" % (Lt.min(), Lt.max()))
    fits = {h: mc.m7_band(c["E"], c["f_t"], c["f_c"], c["G_F"], h) for h in (r1(Lt.min()), r1(Lt.mean()))}
    for q in (100, 99, 95, 90):                                                       # the largest band the fit reaches
        h = r1(np.percentile(Lt, q)); fits[h] = mc.m7_band(c["E"], c["f_t"], c["f_c"], c["G_F"], h)
        if fits[h] is not None:
            break
    kn = sorted(h for h, v in fits.items() if v is not None)
    f = {k: np.interp(Lt, kn, [fits[h][k] for h in kn]) for k in ("k1", "c17", "h0")}
    e = -np.linspace(0, 0.04, 401)[1:]; hm = r1(Lt.mean())
    sm = mc._uni(c["E"], fits[hm]["k1"], fits[hm]["c17"], c["f_c"], fits[hm]["h0"], hm, e)
    return (mpl.M7(E=c["E"], nu=c["nu"], fc=c["f_c"], k1=f["k1"], c17=f["c17"], h0=f["h0"]), float(-e[int(np.argmin(sm))]),
            dict(constants="k1, c17, h0 fitted at the bands", knots=kn, out_of_reach=[h for h, v in fits.items() if v is None], above_last_knot=float((Lt > kn[-1]).mean()),
                 fits={str(h): fits[h] for h in kn}))


def run_name(law, n_steps=None):
    """c2, m7 for the runs of the notebook (N_STEPS), <law>_<n>steps for another number of steps."""
    return law if n_steps in (None, N_STEPS) else "%s_%dsteps" % (law, n_steps)


def view_mesh(D, reinf, folder):
    """What the 3-D view draws, in folder/mesh.npz. The skin: the six-node faces that belong to one element, turned outwards and cut
    into four triangles through their mid-edge nodes. The mesh edges of the skin, and its feature edges (the faces on both sides
    more than 25 degrees apart). The roving pieces: their two ends and the matrix W that gives the displacement of every end from
    the nodal displacements, the tie of the solver (the shape functions of the host element at the end, Reinforcement.S)."""
    import scipy.sparse as sp
    from fesolver.elements import MID
    X, tets = D["X"], D["tets"]
    mid = {frozenset(e): 4 + k for k, e in enumerate(MID)}
    F6, opp = [], []
    for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        F6.append(tets[:, [a, b, c, mid[frozenset((a, b))], mid[frozenset((b, c))], mid[frozenset((a, c))]]]); opp.append(tets[:, 6 - a - b - c])
    F6, opp = np.vstack(F6), np.concatenate(opp)
    _, inv, cnt = np.unique(np.sort(F6[:, :3], axis=1), axis=0, return_inverse=True, return_counts=True)
    on = cnt[inv.ravel()] == 1; F6, opp = F6[on], opp[on]
    nrm = np.cross(X[F6[:, 1]] - X[F6[:, 0]], X[F6[:, 2]] - X[F6[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, X[opp] - X[F6[:, 0]]) > 0                       # the normal away from the fourth node of the element
    F6[flip] = F6[flip][:, [0, 2, 1, 5, 4, 3]]; nrm[flip] *= -1; nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    a, b, c, ab, bc, ca = F6.T
    tris = np.stack([np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))], axis=1).reshape(-1, 3)
    E = np.concatenate([np.stack(q, axis=1) for q in ((a, b, ab), (b, c, bc), (c, a, ca))])     # (corner, corner, mid node), three per face
    face = np.tile(np.arange(len(F6)), 3)
    key, first, inv = np.unique(np.sort(E[:, :2], axis=1), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel(); order = np.argsort(inv, kind="stable"); n_e = np.bincount(inv)
    if not np.all(n_e == 2):
        raise ValueError("the skin of the mesh is not closed: an edge of it belongs to %d faces" % n_e[n_e != 2][0])
    f1, f2 = face[order[0::2]], face[order[1::2]]
    sharp = np.einsum("ij,ij->i", nrm[f1], nrm[f2]) < np.cos(np.radians(25.0))
    Eu = E[first]
    seg = lambda q: np.concatenate([q[:, [0, 2]], q[:, [2, 1]]])                     # noqa: E731  an edge as its two halves through the mid node
    P, nn = reinf.n_pieces, reinf.S.shape[1] // 2
    rows = np.repeat(np.arange(2 * P).reshape(P, 2), nn, axis=1).reshape(P, 2 * nn)   # the end 0 of piece p in row 2 p, the end 1 in row 2 p + 1
    Sg = reinf.S.copy(); Sg[:, :nn] *= -1                                             # S holds -w at the end 0
    W = sp.csr_matrix((Sg.ravel(), (rows.ravel(), (reinf.D // 3).ravel())), shape=(2 * P, len(X)))
    ends = (W @ X).reshape(P, 6)
    folder.mkdir(parents=True, exist_ok=True)
    rl = np.array([q for q, _ in D["rollers"]]); fx = np.array(sorted({d // 3 for d in D["fixed"]}))
    np.savez_compressed(folder / "mesh.npz", X=X.astype(np.float32), tris=tris.astype(np.int32), mesh_edges=seg(Eu).astype(np.int32), edges=seg(Eu[sharp]).astype(np.int32),
                        pieces=ends.astype(np.float32), piece_area=reinf.A.astype(np.float32), W_data=W.data.astype(np.float32), W_indices=W.indices.astype(np.int32),
                        W_indptr=W.indptr.astype(np.int32), rollers=rl.astype(np.int32), roller_cf=np.array([cf for _, cf in D["rollers"]], np.float64), fixed=fx.astype(np.int32), load=np.array(sorted(D["load"]), np.int32), A=np.int32(D["A"]))


def solve(law, n_steps=N_STEPS, substep=SUBSTEP):
    """One run of the deck's model with the law: outputs/wb10_module/<run>.json after every step, and the state of every step
    for the 3-D view in simulations/wb10_module/<run>/."""
    from fesolver import elements as el, nlrun, nonlinear as nl
    from fesolver.constraints import build_T
    N_STEPS, SUBSTEP, law_, law = n_steps, substep, law, run_name(law, n_steps)      # noqa: N806  below, law names the run and its files
    OUT.mkdir(exist_ok=True)
    (OUT / (law + ".pid")).write_text(str(os.getpid()))                               # run() does not start a law that is running
    t0 = time.time()
    D = deck(); X, tets, c, r = D["X"], D["tets"], D["concrete"], D["rovings"]
    n = 3 * len(X)
    mat, eps_c1, how = law_of(law_, D, lambda p, m: print("[%s] %s" % (hms(time.time() - t0), m), flush=True))
    reinf = nl.Reinforcement(X, tets, D["bars"], E_r=r["E_r"], f_y=r["f_ru"], eps_y=r["f_ru"] / r["E_r"], step=PIECE)
    rows = {d: {} for d in D["fixed"]}
    rows.update({3 * p + 2: {3 * p + 1: cf} for p, cf in D["rollers"]})
    load = np.array(sorted(D["load"])); rd = 3 * load + 2
    values = {3 * p + 2: v for p, v in D["load"].items()}
    rows.update({d: {} for d in values})
    T, keep, slaves, Wf, g = build_T(n, rows, values)
    w_imp = float(np.abs(g).max())
    Lt = nl.element_bands(X, tets)
    view = VIEW / law
    for q in view.glob("step_*.npz") if view.exists() else ():
        q.unlink()
    view_mesh(D, reinf, view)
    Av = nlrun._skin_average(tets, np.arange(len(X)), len(X))                         # from the elements to the mean over the elements at each node
    res = dict(law=law_, run=law, name=NAME[law_], range={}, material=how, concrete={k: v for k, v in c.items() if k != "deck"}, rovings=dict(E_r=r["E_r"], f_ru=r["f_ru"], pieces=int(reinf.n_pieces), segments=len(D["bars"])),
               nodes=len(X), tets=len(tets), retained=int(T.shape[1]), bands=[float(Lt.min()), float(Lt.mean()), float(Lt.max())], eps_c1=eps_c1,
               n_steps=N_STEPS, substep=SUBSTEP, max_iter=MAX_ITER, tol=TOL, w_imposed=w_imp, setup_seconds=time.time() - t0,
               w=[], w_imp=[], F=[], iters=[], resid=[], broken=[], eps_r=[], seconds=[], substeps=[], subfail=[], started=time.strftime("%Y-%m-%d %H:%M"))
    print("[%s] %s: %d TET10, %d roving pieces of %d segments, %d retained dofs of %d" % (hms(time.time() - t0), NAME[law_], len(tets), reinf.n_pieces, len(D["bars"]), T.shape[1], n), flush=True)

    def on_step(s, u, state, rf, sig_gp, hist):
        res["w"].append(float(-u[3 * D["A"] + 2])); res["w_imp"].append(float(hist["lam"][-1] * w_imp)); res["F"].append(float(abs(hist["reaction"][-1])) / 1e3)
        res["iters"].append(int(hist["iters"][-1])); res["resid"].append(float(hist["resid"][-1])); res["broken"].append(int(hist["broken"][-1]))
        res["eps_r"].append(float(rf.strain(u)[~rf.broken].max()) if (~rf.broken).any() else 0.0); res["seconds"].append(time.time() - t0)
        res["substeps"].append(int(hist["substeps"][-1])); res["subfail"].append(int(hist["subfail"][-1]))
        # the state of the step for the 3-D view, the fields as fesolver.nlrun defines them: the mean of the element over its Gauss
        # points, then the mean over the elements at a node; the crack opening is the strain past f_t / E times the band of the element
        U = u.reshape(-1, 3); eps_e = np.asarray(el.gauss_strains(X, tets, u)).mean(axis=1); e1_el, _ = el.principal_strains(eps_e)
        s1, s3, _ = el.principal_and_vm(Av @ np.asarray(sig_gp).mean(axis=1)); e1, e3 = el.principal_strains(Av @ eps_e)
        fld = dict(w_cr=Av @ (np.maximum(e1_el - c["f_t"] / c["E"], 0.0) * Lt), sigma_1=s1, sigma_3=s3, eps_1=1e3 * e1, eps_3=1e3 * e3)
        np.savez_compressed(view / ("step_%03d.npz" % s), u=U.astype(np.float32), er=rf.strain(u).astype(np.float32), broken=rf.broken.copy(),
                            **{k: v.astype(np.float32) for k, v in fld.items()})
        for k, v in dict(fld, u_z=U[:, 2], u_abs=np.linalg.norm(U, axis=1)).items():
            res["range"].setdefault(k, []).append([float(v.min()), float(v.max())])
        (OUT / (law + ".json")).write_text(json.dumps(res))
        print("[%s] step %d of %d: w %.2f mm, F %.2f kN, %d iterations in %d increments (%d not converged), residual %.1f %%, %d roving pieces broken" % (
            hms(time.time() - t0), s, N_STEPS, res["w"][-1], res["F"][-1], res["iters"][-1], res["substeps"][-1], res["subfail"][-1], 100 * res["resid"][-1], res["broken"][-1]), flush=True)
    on_step.want_hist = True
    nl.solve(X, tets, mat, {}, reinf=reinf, n_steps=N_STEPS, substep=SUBSTEP, max_iter=MAX_ITER, tol=TOL, update_tangent=True, relax=1.0, ngp=4, implicit=True,
             constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: float(f[rd].sum()), on_step=on_step, log=lambda s: None)
    res["done"] = True; res["total_seconds"] = time.time() - t0
    (OUT / (law + ".json")).write_text(json.dumps(res))
    (OUT / (law + ".pid")).unlink(missing_ok=True)


def run(recalculate=False):
    """The results of both laws, from outputs/wb10_module unless recalculate or missing; the two runs side by side."""
    OUT.mkdir(exist_ok=True)
    def running(law):
        try:
            os.kill(int((OUT / (law + ".pid")).read_text()), 0); return True
        except (OSError, ValueError):
            return False
    while any(running(law) for law in ("c2", "m7")):                                 # a run started elsewhere: its result is waited for
        time.sleep(2.0)
    todo = [law for law in ("c2", "m7") if recalculate or not (OUT / (law + ".json")).exists() or not json.loads((OUT / (law + ".json")).read_text()).get("done")]
    procs = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), law], cwd=ROOT, env=dict(os.environ, MPLBACKEND="Agg"),
                              stdout=open(OUT / (law + ".log"), "w"), stderr=subprocess.STDOUT) for law in todo]
    for p in procs:
        p.wait()
    return {law: json.loads((OUT / (law + ".json")).read_text()) for law in NAME if (OUT / (law + ".json")).exists()}        # c2e when it was run (python outputs/wb10_module.py c2e)


# --------------------------------------------------------------------------------------------- the figure and the table
def _peak(w, F):
    i = int(np.argmax(F)); return float(F[i]), float(w[i])


def _first_rupture(r):
    """The deflection of the first step with a broken roving piece (nan when none broke)."""
    k = np.nonzero(np.array(r["broken"]) > 0)[0]
    return float(r["w"][k[0]]) if len(k) else float("nan")


def _ok(r):
    """The steps in equilibrium: the residual within the limit, in every increment of the step."""
    ok = np.array(r["resid"]) <= TOL
    return ok & (np.array(r["subfail"]) == 0) if r.get("subfail") else ok


def _facts(r):
    """Of a run: the largest load of a step in equilibrium (residual within the limit) and of any step, each with its deflection,
    the deflection and the load at the first broken roving piece, the number of steps over the limit."""
    w, F, ok = np.array(r["w"]), np.array(r["F"]), _ok(r)
    i, j = int(np.argmax(np.where(ok, F, -1.0))), int(np.argmax(F))
    k = np.nonzero(np.array(r["broken"]) > 0)[0]
    i0 = int(k[0]) if len(k) else len(F)                                              # the step of the first rupture: the rise is before it
    res = np.array(r["resid"]); bad = np.nonzero(~ok[:i0])[0]; d = np.diff(np.r_[0, r["broken"]]); c = int(np.argmax(d))
    return dict(F_eq=float(F[i]), w_eq=float(w[i]), F_max=float(F[j]), w_max=float(w[j]), w_rup=float(w[k[0]]) if len(k) else float("nan"),
                F_rup=float(F[k[0]]) if len(k) else float("nan"), over=int((~ok).sum()), n=len(F), w=w, F=F, ok=ok,
                n_rise=i0, ok_rise=int(ok[:i0].sum()), n_after=len(F) - i0, ok_after=int(ok[i0:].sum()),
                w_bad=(float(w[bad[0]]), float(w[bad[-1]])) if len(bad) else (float("nan"),) * 2, res_bad=float(res[bad].max()) if len(bad) else 0.0,
                res_after=float(res[i0:].max()) if i0 < len(F) else 0.0,
                casc=dict(w=float(w[c]), F=float(F[c]), pieces=int(d[c]), F_lo=float(F[c:].min()), F_hi=float(F[c:].max())))


def rows(recalculate=False):
    R = run(recalculate); A = atena(); Tt = tests()
    blank = {"first rovings break": "", "largest load in equilibrium": "", "steps within 5 % before the first rupture": "", "from it on": "", "time": ""}
    out = [{"": name, "largest load": "%.1f kN at %.1f mm" % (F[i], w[i]), "F at 2 mm [kN]": "%.1f" % np.interp(2.0, w[:i + 1], F[:i + 1]),
            "F at 5 mm [kN]": "%.1f" % np.interp(5.0, w[:i + 1], F[:i + 1]), **blank} for name, (w, F, i) in Tt.items()]
    Fa, wa = _peak(A["w"], A["F"])
    out.append({"": "ATENA", "largest load": "%.1f kN at %.1f mm" % (Fa, wa), "F at 2 mm [kN]": "%.1f" % np.interp(2.0, A["w"], A["F"]), "F at 5 mm [kN]": "%.1f" % np.interp(5.0, A["w"], A["F"]), **blank})
    for law in R:
        r = R[law]; q = _facts(r)
        out.append({"": NAME[law] + (", constants of the deck" if law == "c2" else ""), "largest load": "%.1f kN at %.1f mm, residual %.0f %%" % (q["F_max"], q["w_max"], 100 * r["resid"][int(np.argmax(q["F"]))]),
                    "F at 2 mm [kN]": "%.1f" % np.interp(2.0, q["w"], q["F"]), "F at 5 mm [kN]": "%.1f" % np.interp(5.0, q["w"], q["F"]),
                    "first rovings break": "%.1f kN at %.1f mm" % (q["F_rup"], q["w_rup"]), "largest load in equilibrium": "%.1f kN at %.1f mm" % (q["F_eq"], q["w_eq"]),
                    "steps within 5 % before the first rupture": "%d of %d" % (q["ok_rise"], q["n_rise"]), "from it on": "%d of %d" % (q["ok_after"], q["n_after"]), "time": hms(r.get("total_seconds", r["seconds"][-1]))})
    return out


def plot(recalculate=False):
    """F against the midspan deflection: the three tests, ATENA, Cementitious2 and M7 of this solver on ATENA's model."""
    import matplotlib.pyplot as plt
    from module_study import show
    R = run(recalculate); A = atena(); Tt = tests()
    fig, ax = plt.subplots(figsize=(8.6, 5.2), layout="constrained")
    for k, (name, (w, F, i)) in enumerate(Tt.items()):
        ax.plot(w, F, c="0.55", lw=1.0, label="tests WB1, WB2, WB3" if k == 0 else None)
        ax.plot(w[i], F[i], "o", ms=4, c="0.35"); ax.annotate(name, (w[i], F[i]), xytext=(3, 3), textcoords="offset points", fontsize=8, color="0.35")
    ax.plot(np.r_[0, A["w"]], np.r_[0, A["F"]], c="black", lw=1.8, marker="s", ms=3.5, label="ATENA, CC3DNonLinCementitious2, %d steps" % deck()["steps"])
    for law in ("c2", "m7"):
        r = R[law]; w, F, ok = np.r_[0, r["w"]], np.r_[0, r["F"]], np.r_[True, _ok(r)]
        ax.plot(w, F, c=COLS[law], lw=1.8, label="%s, this solver, %d steps, %s" % (NAME[law], len(r["w"]), hms(r.get("total_seconds", r["seconds"][-1]))))
        wr = _first_rupture(r)
        if wr == wr:
            ax.axvline(wr, c=COLS[law], lw=0.7, ls=":")
            ax.annotate("first rovings break, %s" % NAME[law], (wr, 0.6), xytext=(3, 0), textcoords="offset points", fontsize=7, color=COLS[law], rotation=90, va="bottom")
        ax.plot(w[ok], F[ok], ls="none", marker="o", ms=3, c=COLS[law])
        ax.plot(w[~ok], F[~ok], ls="none", marker="o", ms=3, mfc="white", mew=0.7, mec=COLS[law])
    ax.plot([], [], ls="none", marker="o", ms=4, mfc="white", mec="0.3", label="step with a residual over 5 %")
    ax.set_xlabel("midspan deflection $w$ [mm]"); ax.set_ylabel("load $F$ [kN]"); ax.set_xlim(0, 12.5); ax.set_ylim(0, None)
    ax.grid(True, lw=0.3, color="0.88"); ax.set_axisbelow(True); ax.legend(fontsize=8, loc="upper left")
    ax.set_title("WB1.0 module, span 573 mm, line load over 700 mm: the tests, ATENA and both laws of this solver on ATENA's model", fontsize=9)
    plt.show()
    show(rows(), "The largest load, the load on the rise, and for the runs of this solver the first rupture of a roving piece, the largest load of a step in equilibrium (residual within 5 %), the steps within 5 % before the first rupture and from it on, and the computation time")


def view(run="c2", field="w_cr", step=None, height=780, port=8770):
    """The 3-D view of a run inside the notebook: the page /wb10 of the app (fesolver/app/wb10.html), the isoplot of a field on the
    deformed module at every step, the rovings, the force against the deflection. The app is started when it does not answer
    (python -m fesolver.app --no-browser, it keeps running)."""
    import urllib.request
    from IPython.display import IFrame
    url = "http://127.0.0.1:%d" % port

    def up():
        try:
            return urllib.request.urlopen(url + "/api/wb10/runs", timeout=2).status == 200
        except OSError:
            return False
    if not up():
        subprocess.Popen([sys.executable, "-m", "fesolver.app", "--no-browser", "--port", str(port)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(40):
            time.sleep(0.5)
            if up():
                break
    return IFrame("%s/wb10#run=%s&field=%s%s" % (url, run, field, "&k=%d" % step if step else ""), width="100%", height=height)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in NAME:
        if len(sys.argv) > 2:                                                        # another number of steps, without halving unless given
            solve(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
        else:
            solve(sys.argv[1])
    else:
        run("recalculate" in sys.argv)
        for r in rows():
            print(r)


# --------------------------------------------------------------------------------------------- the markdown of the notebook
def text(part):
    """The markdown of the notebook section, part 'intro', 'results' or 'view', with the numbers of the deck and of outputs/wb10_module."""
    D = deck(); c, r = D["concrete"], D["rovings"]
    if part == "intro":
        ys = sorted({round(float(D["X"][p, 1]), 1) for p, _ in D["rollers"]}); xl = [float(D["X"][p, 0]) for p in D["load"]]
        return r"""## The WB1.0 module: Cementitious2 and M7 against ATENA and the tests

The model is the ATENA task of the WB1.0 module as it stands (`WB1.0/wb_module.gid/AtenaCalculation/wb_module.inp`): its %d nodes and %d ten-node tetrahedra, the module with the web in its central valley, and its %d roving segments of %.2f and %.2f mm² embedded as pieces of %g mm. The nodes of the two lines $y=\pm%.1f$ mm slide on a plane inclined by %.1f° to the horizontal, $u_z=\mp%.4f\,u_y$, the two nodes $(\pm%.1f, 0, 0)$ are held in $x$ and $y$, and the line $y=0$ from $x=%.0f$ to $%.0f$ mm is pushed down by %g mm, in %d steps in ATENA and in %d steps of %.1f mm here. $F$ is the sum of the reactions of that line and $w$ the deflection of the node A at the bottom centre, as the monitors of the deck.

The concrete is the deck's, $E=%.0f$ MPa, $\nu=%.1f$, $f_t=%.2f$ MPa, $f_c=%.1f$ MPa, $G_F=%.3f$ N/mm, and the rovings $E_r=%.0f$ MPa with the rupture at %.0f MPa. Cementitious2 takes every constant of the deck, so it is the law of the ATENA run. M7 has no such constants, and its $k_1$, $c_{17}$ and $h_0$ are fitted so that its point has $f_t$, $f_c$ and $G_F$ at the band of every element, %.1f to %.1f mm. The solver settings are those of the app, 5 %% residual and 40 iterations. A step that does not converge is halved up to %s, and when the smallest step fails too the step is taken in one increment and its best iterate kept. The tests are WB1, WB2 and WB3, the load cell against the LVDT at midspan.""" % (
            len(D["X"]), len(D["tets"]), len(D["bars"]), min(r["area"].values()), max(r["area"].values()), PIECE, abs(ys[0]), np.degrees(np.arctan(abs(D["rollers"][0][1]))), abs(D["rollers"][0][1]), abs(float(D["X"][D["fixed"][0] // 3, 0])), min(xl), max(xl),
            abs(next(iter(D["load"].values()))), D["steps"], N_STEPS, abs(next(iter(D["load"].values()))) / N_STEPS, c["E"], c["nu"], c["f_t"], c["f_c"], c["G_F"], r["E_r"], r["f_ru"], *_bands(), {1: "once", 2: "twice"}.get(SUBSTEP, "%d times" % SUBSTEP))
    if part == "results":
        R = run(); A = atena(); Tt = tests(); Fa, wa = _peak(A["w"], A["F"])
        q2, q7 = _facts(R["c2"]), _facts(R["m7"]); m = R["m7"]["material"]
        at = lambda q, x: float(np.interp(x, q["w"], q["F"])); ata = lambda x: float(np.interp(x, A["w"], A["F"]))      # noqa: E731
        FR = [F[i] for w, F, i in Tt.values()]; wR = [w[i] for w, F, i in Tt.values()]
        C = {law: _facts(json.loads((OUT / (law + "_30steps.json")).read_text())) for law in ("c2", "m7") if (OUT / (law + "_30steps.json")).exists()}
        T = lambda n, x: float(np.interp(x, Tt[n][0][:Tt[n][2] + 1], Tt[n][1][:Tt[n][2] + 1]))      # noqa: E731
        P = [r"""ATENA reaches %.1f kN at $w=%.1f$ mm and falls to %.1f kN. The tests reach %.1f to %.1f kN at %.1f to %.1f mm.""" % (
            Fa, wa, A["F"][-1], min(FR), max(FR), min(wR), max(wR))]
        P.append(r"""**The steps in equilibrium.** Before the first roving rupture %d of the %d steps of Cementitious2 and %d of the %d steps of M7 end within 5 %%. The steps over the limit lie between %.1f and %.1f mm for Cementitious2, with residuals up to %.0f %%, and between %.1f and %.1f mm for M7, with up to %.0f %%. In them the smallest step does not converge either. From the first rupture on %d of %d and %d of %d steps are within the limit, the first ones after it.""" % (
            q2["ok_rise"], q2["n_rise"], q7["ok_rise"], q7["n_rise"], *q2["w_bad"], 100 * q2["res_bad"], *q7["w_bad"], 100 * q7["res_bad"],
            q2["ok_after"], q2["n_after"], q7["ok_after"], q7["n_after"]))
        if len(C) == 2:
            P[-1] += r""" In ATENA's %d steps the same runs had %d of %d and %d of %d steps within the limit before the rupture and %d of %d and %d of %d from it on. The finer steps move the load at 5 mm from %.1f to %.1f kN for Cementitious2 and from %.1f to %.1f kN for M7, and the first rupture from %.1f to %.1f mm and from %.1f to %.1f mm.""" % (
                C["c2"]["n"], C["c2"]["ok_rise"], C["c2"]["n_rise"], C["m7"]["ok_rise"], C["m7"]["n_rise"], C["c2"]["ok_after"], C["c2"]["n_after"], C["m7"]["ok_after"], C["m7"]["n_after"],
                at(C["c2"], 5.0), at(q2, 5.0), at(C["m7"], 5.0), at(q7, 5.0), C["c2"]["w_rup"], q2["w_rup"], C["m7"]["w_rup"], q7["w_rup"])
        k2, k7 = q2["casc"], q7["casc"]
        P.append(r"""**Cementitious2 with the constants of the deck** follows ATENA from below, with %.0f %% of its load at 2 mm and %.0f %% at 5 mm. Its first roving pieces break at $w=%.1f$ mm and %.1f kN, %.1f mm before ATENA's maximum, and its largest load in equilibrium is %.1f kN at %.1f mm. After that step the residual grows to %.0f %%, so the %.1f kN at %.1f mm are a best iterate and not a load in equilibrium. At %.1f mm %d pieces break in one step and the force is %.1f kN, where ATENA has %.1f kN. From there on it stays between %.1f and %.1f kN, and ATENA goes down to %.1f kN.""" % (
            100 * at(q2, 2.0) / ata(2.0), 100 * at(q2, 5.0) / ata(5.0), q2["w_rup"], q2["F_rup"], wa - q2["w_rup"], q2["F_eq"], q2["w_eq"],
            100 * q2["res_after"], q2["F_max"], q2["w_max"], k2["w"], k2["pieces"], k2["F"], ata(k2["w"]), k2["F_lo"], k2["F_hi"], A["F"][-1]))
        P.append(r"""**M7** is softer on the rise, with %.0f %% of ATENA's load at 2 mm and %.0f %% at 5 mm. Its first pieces break at $w=%.1f$ mm and %.1f kN, and its largest load in equilibrium is %.1f kN at %.1f mm. After that step the residual grows to %.0f %% and the force of the best iterates rises to %.1f kN at %.1f mm. At %.1f mm %d pieces break in one step and the force is %.1f kN. The constants of M7 are fitted at the bands %s mm. At %s mm, the largest element, M7 does not reach $G_F$ with this $f_t$, and the %.1f %% of the elements above %.1f mm keep the constants of that band. With these constants the M7 point reaches $f_c$ at %.0f per mille, where the deck's Cementitious2 has %.1f per mille.""" % (
            100 * at(q7, 2.0) / ata(2.0), 100 * at(q7, 5.0) / ata(5.0), q7["w_rup"], q7["F_rup"], q7["F_eq"], q7["w_eq"],
            100 * q7["res_after"], q7["F_max"], q7["w_max"], k7["w"], k7["pieces"], k7["F"],
            ", ".join("%g" % h for h in m["knots"]), " and ".join("%g" % h for h in m["out_of_reach"]), 100 * m["above_last_knot"], m["knots"][-1],
            1e3 * R["m7"]["eps_c1"], 1e3 * R["c2"]["eps_c1"]))
        P.append(r"""Against the tests: WB1 and WB2 carry %.1f and %.1f kN at 2 mm and %.1f and %.1f kN at 5 mm, WB3 %.1f and %.1f kN. Cementitious2 has %.1f and %.1f kN, M7 %.1f and %.1f kN, ATENA %.1f and %.1f kN.""" % (
            T("WB1", 2.0), T("WB2", 2.0), T("WB1", 5.0), T("WB2", 5.0), T("WB3", 2.0), T("WB3", 5.0),
            at(q2, 2.0), at(q2, 5.0), at(q7, 2.0), at(q7, 5.0), ata(2.0), ata(5.0)))
        P.append(r"""One rule of this solver's Cementitious2 is off in this run. It takes the tensile strength of a point whose compressive strain has passed $f_{c0}/E$. The deck has $f_{c0}=2.1\,f_t=%.2f$ MPa, so the rule acts at %.2f per mille, and the run with it has no step in equilibrium (`outputs/wb10_module/c2_crush_rule.json`). The runs took %s with Cementitious2 and %s with M7.""" % (
            -D["concrete"]["deck"]["FC0"], 1e3 * -D["concrete"]["deck"]["FC0"] / D["concrete"]["E"], hms(R["c2"]["total_seconds"]), hms(R["m7"]["total_seconds"])))
        return "\n\n".join(P)
    if part == "view":
        return r"""### The 3-D view of the steps

Every run keeps the state of each step in `simulations/wb10_module/`, and the page below reads them. It draws one field as an isoplot on the deformed module, the crack opening $(\varepsilon_1-f_t/E)\,h$ with $h$ the band of the element, the principal stresses and strains or the displacement. The rovings come on request, coloured by their strain up to the rupture, the broken pieces black. The step is chosen with the slider or by a click on the curve, and a step whose residual stayed over 5 % is marked as a best iterate. In the app it is the page *Post-processing*, *WB1.0 module, ATENA model* (`python -m fesolver.app`)."""
    raise ValueError(part)


def _bands():
    R = {law: json.loads((OUT / (law + ".json")).read_text()) for law in ("c2", "m7") if (OUT / (law + ".json")).exists()}
    b = next(iter(R.values()))["bands"]
    return b[0], b[2]
