"""The bending coupon in the results explorer: the mesh, the stress, the crack opening and the rovings of every step (user, 2 Nov
2026: "can you plot the coupons with the html with the mesh and the stress and crack distribution?").

results(run): a Results from a run of outputs/run_bending.py with the flags snap and stress, bending or tension, TET10 or wedge, one case per step, on the skin of
its mesh. Each skin face is four triangles through its mid-edge nodes, so that the page draws the quadratic element as it deforms; the sides of a wedge are cut through the
depth (shell.skin). The strain and the stress at the skin come from fesolver/recovery.py: the strain by a patch fit, the stress from the material law at the node, no stress
is extrapolated. The cracks are drawn on the elements as ATENA does, a plate per integration point with its opening (eps_1 - f_t/E) h, h the band of the element, normal to the
largest principal strain at the first opening, the rovings as cylinders of their area coloured by their stress. The stress of the composite (user, 4 Nov 2026: "I also want the stress on the composite, not only on the concrete") adds to the concrete
the stress of the rovings smeared over the section, share(...) and composite(...): its integral over a section is the force and the moment of that section.
export(run, out): <name>_results.json and <name>_explorer.html; show(run): the page for a notebook cell; pair(bending, tension): the page with both coupons."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import scipy.sparse as sp

from . import elements as el
from . import nonlinear as nl
from . import recovery as rc
from . import shell
from .explorer import export_explorer, notebook_embed
from .results import Case, Results

# the faces of a TET10: corners a, b, c, mid-edge nodes ab, bc, ca (elements.MID) and the opposite corner
FACES = ((0, 1, 2, 4, 5, 6, 3), (0, 1, 3, 4, 9, 7, 2), (1, 2, 3, 5, 8, 9, 0), (0, 2, 3, 6, 8, 7, 1))
REF = Path(__file__).resolve().parent.parent / "outputs" / "reference_curves.json"
LAWS = {"Cementitious2": "c2", "M7": "m7"}


def skin(X, tets):
    """The outer faces of the mesh, split at the mid-edge nodes: nodes (index into X), triangles, facets (the sides of the box),
    the element edges and the feature edges, in skin numbers."""
    seen = {}
    for t, tet in enumerate(tets):
        for f in FACES:
            seen.setdefault(tuple(sorted(int(tet[i]) for i in f[:3])), []).append((t, f))
    tris, facet, medges = [], [], []
    for key, owners in seen.items():
        if len(owners) != 1:
            continue
        t, f = owners[0]
        a, b, c, ab, bc, ca, opp = (int(tets[t][i]) for i in f)
        n = np.cross(X[b] - X[a], X[c] - X[a])
        if n @ (X[opp] - X[a]) > 0:                       # outward winding
            b, c, ab, ca = c, b, ca, ab; n = -n
        k = int(np.argmax(np.abs(n))); fid = 2 * k + (n[k] > 0)
        for q in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
            tris.append(q); facet.append(fid)
        medges += [(a, ab), (ab, b), (b, bc), (bc, c), (c, ca), (ca, a)]
    tris, facet = np.array(tris, int), np.array(facet, int)
    idx, inv = np.unique(tris, return_inverse=True); tris = inv.reshape(tris.shape)
    pos = {int(v): i for i, v in enumerate(idx)}
    medges = np.unique(np.sort(np.array([(pos[a], pos[b]) for a, b in medges], int), axis=1), axis=0)
    return idx, tris, facet, medges, shell.feature_edges(tris, facet)


def tests(kind="bending", gauge=300.0):
    """The tests of a coupon and their mean up to the shortest test, for the chart: tension as the elongation of the gauge length."""
    R = json.loads(REF.read_text())[kind]
    get = (lambda c: np.asarray(c["w_mm"], float)) if kind == "bending" else (lambda c: gauge * np.asarray(c["eps"], float))
    cs = [(k, np.maximum.accumulate(get(c)), np.asarray(c["F_N"], float)) for k, c in R.items()]
    g = np.linspace(0.0, min(x.max() for _, x, _ in cs), 120)
    m = np.mean([np.interp(g, x, y) for _, x, y in cs], axis=0)
    thin = lambda x, y: dict(w=np.round(x[:: max(1, len(x) // 150)], 3).tolist(), F=np.round(y[:: max(1, len(x) // 150)], 1).tolist())   # noqa: E731
    return [dict(name=k, **thin(x, y)) for k, x, y in cs] + [dict(name="mean", mean=True, w=np.round(g, 3).tolist(), F=np.round(m, 1).tolist())]


CONVERGED = 0.10     # the residual up to which the force of a step counts: past it the best iterate of a step with a crack that oscillates holds no equilibrium (417 N with 62 %, the next step 232 N with 1 %)


def last_step(relres, broken=None, limit=CONVERGED):
    """The number of steps to show: up to the last converged step, what follows has no equilibrium to the end of the run."""
    ok = np.flatnonzero(np.asarray(relres, float) <= limit)
    return int(ok[-1]) + 1 if len(ok) else 0


def _rovings(X, tets, Z, f_ru, E_r, keep=None):
    """The pieces of Reinforcement: their ends, the displacement of the ends by the shape functions of the host, the radius of their area, the warp line of each
    (-1 for the weft) and, per step, their stress by the law of Reinforcement.sigma, their strain [per mille] and the broken ones."""
    from scipy.spatial import cKDTree
    tree = cKDTree(X[tets[:, :4]].mean(axis=1)); step = float(Z["step"]); x0, W, D, rad, line = [], [], [], [], []
    ys = np.unique(np.round([p[1] for p, q in zip(Z["p0"], Z["p1"]) if abs(q[0] - p[0]) > abs(q[1] - p[1])], 3)).tolist()
    for p0, p1, area in zip(Z["p0"], Z["p1"], Z["A"]):
        d = p1 - p0; n = max(1, int(np.ceil(np.linalg.norm(d) / step)))
        pts = [p0 + d * k / n for k in range(n + 1)]
        hosts = [nl._host(X, tets, q, quadratic=True, tree=tree) for q in pts]
        warp = abs(d[0]) > abs(d[1])
        for k in range(n):
            x0.append(np.r_[pts[k], pts[k + 1]]); D.append((hosts[k][0], hosts[k + 1][0])); W.append((hosts[k][1], hosts[k + 1][1]))
            rad.append(float(np.sqrt(area / np.pi))); line.append(ys.index(round(float(p0[1]), 3)) if warp else -1)
    D, W = np.asarray(D), np.asarray(W); U = Z["u"]; er = Z["er"]; x0 = np.array(x0)
    assert len(x0) == er.shape[1], "the pieces differ from the run's"
    U, er, broken_ = U[:keep], er[:keep], Z["broken"][:keep]
    du = np.stack([np.einsum("pi,spi->sp", W[:, e], U[:, D[:, e] + c]) for e in (0, 1) for c in (0, 1, 2)], axis=2)   # (steps, pieces, 6)
    eps_u = 1.01 * f_ru / E_r; em = np.clip(er, 0.0, None); broken = broken_
    sig = np.where(broken | (em > eps_u), np.clip(0.01 * f_ru + E_r * (em - eps_u), 0.0, 0.01 * f_ru), np.clip(E_r * em, 0.0, f_ru))
    return dict(f_ru=f_ru, x0=np.round(x0, 2).tolist(), du=np.round(du, 2).tolist(), r=np.round(rad, 3).tolist(), line=line, sig=np.round(sig, 1).tolist(), eps=np.round(1e3 * er, 3).tolist(), broken=broken.astype(int).tolist()), (x0, np.pi * np.array(rad) ** 2, sig)


def share(X, x0, A, sig, at):
    """The stress of the rovings smeared over the section of a flat coupon, at the points at (n, 3), per step: s_x(x) = sum_r A_r sigma_r(x) / (b h) over the warp lines r, sigma_r read along its line, s_y(y) = sum_r A_r sigma_r(y) / (L h) over the
    weft lines, (steps, n, 2), and the first moment of each about mid-depth, sum_r A_r sigma_r (z_r - z_m) / (b h), same shape."""
    a, b_ = x0[:, :3], x0[:, 3:]; mid = 0.5 * (a + b_); warp = np.abs(b_[:, 0] - a[:, 0]) > np.abs(b_[:, 1] - a[:, 1]); z_m = 0.5 * (X[:, 2].min() + X[:, 2].max())
    b, L, h = np.ptp(X[:, 1]), np.ptp(X[:, 0]), np.ptp(X[:, 2]); s, m = np.zeros((len(sig), len(at), 2)), np.zeros((len(sig), len(at), 2))
    for k, (on, along, across, width) in enumerate(((warp, 0, 1, b), (~warp, 1, 0, L))):
        for line in np.unique(np.round(mid[on, across], 3)):
            q = np.flatnonzero(on & (np.round(mid[:, across], 3) == line)); q = q[np.argsort(mid[q, along])]
            v = np.stack([np.interp(at[:, along], mid[q, along], row) for row in sig[:, q]]) * A[q[0]] / (width * h)
            s[:, :, k] += v; m[:, :, k] += v * (mid[q[0], 2] - z_m)
    return s, m


def composite(sn, s, m, z, z_m, h):
    """The stress of the composite at the skin nodes: the concrete (n, 6) in the order xx, yy, zz, xy, yz, zx plus the rovings, linear over the depth with their force and moment about mid-depth, s + 12 m (z - z_m) / h^2 [derived here]. The rovings at mid-depth give m = 0."""
    out = np.array(sn, float); out[:, :2] += s + 12.0 * m * (z - z_m)[:, None] / h ** 2
    return out


def _section(X, tets, Z, rule, B, keep=None, dx=10.0):
    """The strain eps_x [per mille] at the sections of a wedge plate per step, (steps, heights, sections): the mean of the integration points across the width at every height of the rule, sections dx apart. Not the skin field, whose fit over the patch of elements flattens the peak at midspan by 5 to 10 %."""
    if tets.shape[1] <= 10:
        return None
    gp = rc.gp_xyz(X, tets, rule).reshape(-1, 3); z = np.round(gp[:, 2], 3); zs = np.unique(z); xs = dx * np.arange(np.ceil(X[:, 0].min() / dx), np.floor(X[:, 0].max() / dx) + 1)
    at = np.clip(np.round((gp[:, 0] - xs[0]) / dx).astype(int), 0, len(xs) - 1); out = []
    for u in Z["u"][:keep].astype(float):
        e = 1e3 * rc.gp_strains(B, tets, u)[:, :, 0].ravel(); row = []
        for zk in zs:
            on = z == zk; n = np.bincount(at[on], minlength=len(xs)); ok = n > 0
            row.append(np.interp(xs, xs[ok], np.bincount(at[on], e[on], len(xs))[ok] / n[ok]))
        out.append(row)
    return dict(x=xs.tolist(), z=zs.tolist(), eps=np.round(out, 3).tolist())


def _cracks(X, tets, Z, rule, B, bands, f_t, E_c, fac=None, w_min=0.02, keep=None):
    """The cracks at the integration points, ATENA's picture: for the points that ever open past w_min their place, the size of the plate and the normal at the first
    opening (a fixed crack), per step the points open past w_min, their opening and the displacement of the point."""
    gp = rc.gp_xyz(X, tets, rule); T, g = gp.shape[:2]; Ng = rc.gp_N(tets, rule); h_e = np.repeat(bands, g); ft_e = f_t * (1.0 if fac is None else np.repeat(np.asarray(fac, float), g))
    if tets.shape[1] > 10:
        m, n, _ = shell.parse(rule); A = 0.5 * bands ** 2; depth = np.ptp(X[:, 2])
        size = np.c_[np.sqrt(A / m), np.full(T, depth / n)]
    else:
        V = np.abs(el.jacobians(X, tets)[2]); size = np.tile(np.cbrt(V / g)[:, None], (1, 2))
    size = np.repeat(size, g, axis=0)
    normal = np.zeros((T * g, 3)); seen = np.zeros(T * g, bool); raw = []
    for u in Z["u"][:keep].astype(float):
        e = rc.gp_strains(B, tets, u).reshape(-1, 6)
        M = np.empty((len(e), 3, 3))
        M[:, 0, 0], M[:, 1, 1], M[:, 2, 2] = e[:, 0], e[:, 1], e[:, 2]
        M[:, 0, 1] = M[:, 1, 0] = 0.5 * e[:, 3]; M[:, 1, 2] = M[:, 2, 1] = 0.5 * e[:, 4]; M[:, 0, 2] = M[:, 2, 0] = 0.5 * e[:, 5]
        lam, Q = np.linalg.eigh(M); w = (lam[:, 2] - ft_e / E_c) * h_e; on = np.flatnonzero(w >= w_min)
        new = on[~seen[on]]; normal[new] = Q[new, :, 2]; seen[new] = True
        du = np.einsum("gc,tci->tgi", Ng, u.reshape(-1, 3)[tets]).reshape(-1, 3)
        raw.append((on, w[on], du[on]))
    ever = np.flatnonzero(seen); pos = -np.ones(T * g, int); pos[ever] = np.arange(len(ever))
    return dict(x0=np.round(gp.reshape(-1, 3)[ever], 1).tolist(), size=np.round(size[ever], 1).tolist(), n=np.round(normal[ever], 3).tolist(),
                steps=[dict(i=pos[on].tolist(), w=np.round(w, 3).tolist(), du=np.round(du, 1).ravel().tolist()) for on, w, du in raw])


def results(run, eps_c1=None, name=None, f_c=89.5, l_e=None):
    run = Path(run); R = json.loads(run.read_text()); Z = np.load(run.with_name(run.stem + "_snapshots.npz"))
    if "sig" not in Z.files:
        raise ValueError("%s has no stress of the Gauss points: run_bending.py with the flags snap stress" % run.name)
    if "law_args" not in R:
        raise ValueError("%s has no constants of its law: run it again" % run.name)
    X, tets = Z["nodes"], Z["tets"]; M = R["material"]; law = LAWS.get(M.get("law"), M.get("law")); kind = R.get("kind", "bending")
    lawname = {"c2": "Cementitious2", "m7": "M7"}.get(law, law); rule = rc.parse_rule(Z["rule"]) if "rule" in Z.files else 4
    E, f_t, f_ru, E_r = float(M["E"]), float(M["ft"]), float(M["f_ru"]), float(M["E_r"])
    if tets.shape[1] > 10:
        I, tris, facet, medges, edges = shell.skin(X, tets, 7)
    else:
        idx, tris, facet, medges, edges = skin(X, tets); I = sp.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), len(X)))
    Xs = I @ X; D = I.shape[0]
    bands = nl.element_bands(X, tets); h = I @ rc.element_to_nodes(tets, bands, len(X))
    n_keep = max(1, last_step(R["relres"], R["broken"]))
    w, F = np.asarray(R["w_mm"], float)[:n_keep], np.asarray(R["F_N"], float)[:n_keep]; br = np.asarray(R["broken"], int)[:n_keep]; res = np.asarray(R["relres"], float)[:n_keep]; er = Z["er"]
    b = float(X[:, 1].max()); zt = float(X[:, 2].max()); x_lo, x_hi = float(X[:, 0].min()), float(X[:, 0].max())
    if kind == "tension":
        lines = lambda x: [[[x, -b, z], [x, b, z]] for z in (0.0, zt)]      # noqa: E731
        sup = [dict(module=0, edge=[0, 0], name="the end x = %g mm, u_x = 0" % x_lo, directions=["x"], normal=[1, 0, 0], edge_points=lines(x_lo))]
        load = [dict(type="displacement", u=[1, 0, 0], edge_points=lines(x_hi))]
    else:
        xs = np.sort(X[Z["sup"], 0]); xl, xr = float(xs[0]), float(xs[-1])
        # run_bending.py: u_z = 0 on both lines, u_x = 0 on the left one, u_y = 0 at its middle node; u_z imposed on the top line at midspan
        sup = [dict(module=0, edge=[0, 0], name="support line x = %g mm, a pin (u_y at its middle node only)" % xl, directions=["x", "z"], normal=[0, 0, 1], edge_points=[[[xl, -b, 0.0], [xl, b, 0.0]]]),
               dict(module=0, edge=[0, 0], name="support line x = %g mm, a roller" % xr, directions=["z"], normal=[0, 0, 1], edge_points=[[[xr, -b, 0.0], [xr, b, 0.0]]])]
        load = [dict(type="displacement", u=[0, 0, -1], edge_points=[[[0.0, -b, zt], [0.0, b, zt]]])]
    PART = (("sigma_x", True, "longitudinal stress σ_x"), ("sigma_1", True, "largest principal stress σ₁"), ("sigma_3", True, "smallest principal stress σ₃"), ("sigma_vM", False, "von Mises stress σᵥᴹ"))
    defs = dict(w_cr=("mm", False, "crack opening (ε₁ − f_t/E) h of the element's band"), **{k: ("MPa", sg, "concrete, " + lab) for k, sg, lab in PART}, **{k + "_comp": ("MPa", sg, "composite, " + lab) for k, sg, lab in PART},
                eps_x=("‰", True, "longitudinal strain ε_x"), eps_1=("‰", True, "largest principal strain ε₁"), eps_3=("‰", True, "smallest principal strain ε₃"))
    B, _, _ = nl._gp_B(X, tets, rule); A = rc.patch_matrix(X, tets, rc.gp_xyz(X, tets, rule))
    to_skin = lambda v: I @ rc.element_to_nodes(tets, v, len(X))             # noqa: E731
    fac = R.get("ft_factor"); rov, pieces = _rovings(X, tets, Z, f_ru, E_r, n_keep)
    s_r, m_r = share(X, *pieces, Xs); z_m = 0.5 * (zt + float(X[:, 2].min()))
    free_z = np.ones(D, bool) if shell.enhanced(rule) else (np.abs(Xs[:, 2] - X[:, 2].min()) < 1e-6) | (np.abs(Xs[:, 2] - X[:, 2].max()) < 1e-6)   # sigma_z = 0: an enhanced wedge everywhere, else the free faces
    points = rc.LawPoints(M["law"], R["law_args"], h, at_points=to_skin, free_z=free_z, ft_factor=None if fac is None else to_skin(fac))
    cases = []; what = "deflection" if kind == "bending" else "elongation"
    for i in range(len(w)):
        u = Z["u"][i].astype(float)
        en = I @ (A @ rc.gp_strains(B, tets, u).reshape(-1, 6)); sn = points.step(en, to_skin(Z["sr"][i - 1]) if "sr" in Z.files and i > 0 else None); en = points.eps
        s1, s3, vm = el.principal_and_vm(sn); e1, e3 = el.principal_strains(en)
        sc = composite(sn, s_r[i], m_r[i], Xs[:, 2], z_m, np.ptp(X[:, 2])); c1, c3, cm = el.principal_and_vm(sc)
        val = dict(w_cr=np.maximum(e1 - f_t / E, 0.0) * h, sigma_x=sn[:, 0], sigma_1=s1, sigma_3=s3, sigma_vM=vm, sigma_x_comp=sc[:, 0], sigma_1_comp=c1, sigma_3_comp=c3, sigma_vM_comp=cm, eps_x=1e3 * en[:, 0], eps_1=1e3 * e1, eps_3=1e3 * e3)
        fields = {k: dict(values=val[k], unit=u_, signed=sg, label=lab) for k, (u_, sg, lab) in defs.items()}
        if eps_c1:
            fields["eta_c"] = dict(values=np.maximum(-e3, 0.0) / eps_c1, unit="-", signed=False, label="compressive strain over the peak strain ε_c1")
        keep = ~Z["broken"][i]
        scalars = [dict(name="F", value=F[i] / 1e3, unit="kN", note="force at the imposed " + what), dict(name="w", value=w[i], unit="mm", note="imposed " + what),
                   dict(name="sigma_x,max", value=float(sn[:, 0].max()), unit="MPa", note="largest longitudinal stress of the concrete at the skin"),
                   dict(name="sigma_x,min", value=float(sn[:, 0].min()), unit="MPa", note="smallest longitudinal stress of the concrete at the skin"),
                   dict(name="sigma_x,comp,max", value=float(sc[:, 0].max()), unit="MPa", note="largest longitudinal stress of the composite at the skin, concrete and rovings"),
                   dict(name="sigma_x,comp,min", value=float(sc[:, 0].min()), unit="MPa", note="smallest longitudinal stress of the composite at the skin, concrete and rovings"),
                   dict(name="eps_3,min", value=float(1e3 * e3.min()), unit="‰", note="most compressive principal strain at the skin"),
                   dict(name="sigma_r,max", value=float(np.clip(E_r * er[i][keep], 0.0, f_ru).max()) if keep.any() else 0.0, unit="MPa", note="largest stress of the unbroken roving pieces"),
                   dict(name="eps_r,max", value=100 * float(er[i][keep].max()) if keep.any() else 0.0, unit="%", note="largest strain of the unbroken roving pieces"),
                   dict(name="broken", value=int(br[i]), unit="pieces", note="roving pieces broken"),
                   dict(name="residual", value=float(res[i]), unit="-", note="relative residual of the step (the solver aims at 0.05, past %g the step holds no equilibrium)" % CONVERGED),
                   dict(name="iterations", value=int(R["iters"][i]), unit="-", note="iterations of the step")]
        cases.append(Case(f"step {i + 1}: w {w[i]:.2f} mm, F {F[i] / 1e3:.3f} kN", f"{lawname}, {kind} coupon", I @ Z["u"][i].reshape(-1, 3).astype(float), fields, scalars, sup, load))
    if l_e is None:
        l_e = round(float(np.median(bands)), 1)
    name = name or run.stem; element = "TET10, %s points" % rule if tets.shape[1] == 10 else "wedge %d, rule %s" % (tets.shape[1], rule)
    gauge = float(R.get("gauge", 300.0))
    meta = dict(mock=False, kind=kind + " coupon", coupon=True, instructions=[], assembly="coupon", nonlinear=True, solver=lawname,
                curve=dict(w=w.tolist(), F=F.tolist(), resid=res.tolist(), broken=br.tolist(), tests=tests(kind, gauge), converged=CONVERGED, xlabel=("deflection w [mm]" if kind == "bending" else "elongation of the %g mm gauge length [mm]" % gauge), title=f"Force against {what}"),
                rovings=rov, section=_section(X, tets, Z, rule, B, n_keep), cracks=_cracks(X, tets, Z, rule, B, bands, f_t, E, fac, keep=n_keep),
                open=dict(step=int(np.argmax(np.where(res <= CONVERGED, F, -np.inf))), az=-35, el=30, field="sigma_x_comp", k=(1 if kind == "bending" else 10)), mesh=dict(l_e=l_e, nodes=len(X), tets=len(tets), dofs=3 * len(X), retained=3 * len(X)), date=time.strftime("%Y-%m-%d"), name=name,
                seconds=round(float(R.get("dt_s", 0.0)), 1), note=f"{lawname}, {element}, {len(tets)} elements, {er.shape[1]} roving pieces of {float(Z['step']):g} mm, f_t {f_t:g} MPa, G_F {float(M['Gf']):g} N/mm, E_r {E_r / 1e3:g} GPa, f_ru {f_ru:g} MPa, solved in {float(R.get('dt_s', 0.0)):.0f} s")
    meta["model"] = _model_rows(run, R, M, kind, lawname, element, X, tets, er.shape[1], float(Z["step"]), l_e, gauge)
    return Results(Xs, np.zeros(D, int), tris, np.zeros(len(tris), int), facet, edges, [dict(index=0, type="coupon")], [], cases,
                   dict(E=E, f_t=f_t, f_c=f_c, G_F=float(M["Gf"]), E_r=E_r, f_ru=f_ru), meta, mesh_edges=medges)



def _model_rows(run, R, M, kind, lawname, element, X, tets, n_pieces, step, l_e, gauge):
    """The side table of the explorer for a coupon run (results.model_rows); the job of the run, when there is one, names the element."""
    from .results import model_rows
    job = run.parent / "job.json"; q = json.loads(job.read_text()) if job.exists() else {}
    try:
        from .coupon_jobs import ELEMENTS, LEGACY
        element = ELEMENTS[q["element"]][0] if q.get("element") in ELEMENTS else element
        q = dict(LEGACY, **q) if q else q                                  # a job from before a setting ran with its old value
    except Exception:
        pass
    m7, wedge = M.get("law", "").startswith("m7"), tets.shape[1] > 10
    L = X.max(0) - X.min(0)
    geo = f"{kind} coupon, {L[0]:.0f} × {L[1]:.0f} × {L[2]:.0f} mm" + (f", gauge length {gauge:g} mm" if kind == "tension" else ", three-point bending")
    pair = "" if m7 else ("; paired with M7 as in the modules (compression fitted to M7, ATENA's one-law rules off)" if q.get("equiv") else "; ATENA's compression")
    conc = (f"{lawname}: E {float(M['E']):g} MPa, f_t {float(M['ft']):g} MPa, f_c {float(M.get('fc', 89.5)):g} MPa, G_F {float(M['Gf']):g} N/mm" + pair
            + (f"; crack spacing law s_T {q['s_T']:g} mm with G_c {q['G_c']:g} N/mm (fesolver/spacing.py)" if q.get("s_T") and wedge
               else "; no crack spacing law (it needs the wedge), as the modules" if q.get("s_T") else "")
            + "; the final calibration, on the tension coupons only (coupon_jobs.DEFAULTS)")
    reinf = f"embedded truss pieces of {step:g} mm ({n_pieces} pieces), perfect bond: E_r {float(M['E_r']):g} MPa, rupture at f_ru {float(M['f_ru']):g} MPa"
    sl = ("one end held in x, the other pulled along x (imposed elongation)" if kind == "tension" else
          "two support lines (a pin and a roller), imposed deflection on the top line at midspan")
    dw, sub, mx = q.get("dw", 2.0), int(q.get("substep", 0)), int(q.get("max_it", 40))
    steps = (f"0.2 mm steps to w = 2 mm, then {dw:g} mm" if kind == "bending" else "0.01 to 0.2 mm steps") + (f", a step that does not converge halved up to {sub} times" if sub else "")
    it = (f"incremental, {len(R.get('w_mm', []))} steps of displacement control ({steps}); Newton iterations, ATENA's implicit stress update, Crisfield's line search, "
          + ("the secant of M7 with the envelope" if m7 else ("the consistent tangent of Cementitious2" if q.get("consistent", 1) else "the secant of Cementitious2"))
          + f", the matrix rebuilt every iteration; residual limit 5 %, at most {mx} iterations" + (", no stall rule" if q.get("nostall") else ", the stall rule after 10 iterations")
          + ", the best iterate kept where a step does not converge")
    return model_rows(geo, f"{element}, {len(tets)} elements, {len(X)} nodes, median band {l_e:g} mm", conc, reinf, "", sl,
                      "direct sparse factorisation (CHOLMOD; SuperLU when the tangent is not symmetric)", it, float(R.get("dt_s", 0.0)))

def export(run, out=None, eps_c1=None, name=None, l_e=None):
    run = Path(run); out = Path(out) if out else run.parent; r = results(run, eps_c1, name, l_e=l_e); stem = name or run.stem
    r.save(out / f"{stem}_results.json")
    return export_explorer(r, out / f"{stem}_explorer.html") and out / f"{stem}_explorer.html"


def code_time():
    """The last change of the code that writes a record."""
    code = Path(__file__).parent
    return max(f.stat().st_mtime for f in (code / "coupon_html.py", code / "recovery.py", code / "shell.py"))


def _page(run):
    """The page of a run, built again when it is older than the run or the code that writes it."""
    run = Path(run); page = run.with_name(run.stem + "_explorer.html")
    if not page.exists() or page.stat().st_mtime < max(run.stat().st_mtime, code_time(), (Path(__file__).parent / "explorer.py").stat().st_mtime):
        export(run)
    return page.read_text(encoding="utf-8")


def show(run, height=1150):
    """The page of a run for a notebook cell: display(show(run))."""
    return notebook_embed(_page(run), height)


PAIR = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>The coupons</title><style>
body{margin:0;font:13px Georgia,serif;background:#fcfcfb} #tabs{padding:3px 8px;height:22px;display:flex;gap:6px;align-items:center;font-size:12px}
#tabs button{font:inherit;padding:1px 10px;border:1px solid #c9c8c3;background:#fff;border-radius:3px;cursor:pointer} #tabs button.on{background:#00549f;color:#fff;border-color:#00549f}
iframe{border:0;width:100%%;height:calc(100vh - 28px);display:block} textarea{display:none}</style></head><body>
<div id="tabs"><button id="bb" class="on">bending coupon</button><button id="bt">tension coupon</button><span id="note"></span></div>
<iframe id="fb"></iframe><iframe id="ft" style="display:none"></iframe>
<textarea id="db">%s</textarea><textarea id="dt">%s</textarea>
<script>
const $ = i => document.getElementById(i), load = (f, d) => { if (!$(f).srcdoc) { $("note").textContent = "loading ..."; $(f).onload = () => { $("note").textContent = ""; }; $(f).srcdoc = $(d).value; } };
function tab(b) { $("fb").style.display = b ? "" : "none"; $("ft").style.display = b ? "none" : ""; $("bb").classList.toggle("on", b); $("bt").classList.toggle("on", !b); load(b ? "fb" : "ft", b ? "db" : "dt"); }
$("bb").onclick = () => tab(true); $("bt").onclick = () => tab(false); tab(true);
</script></body></html>"""


def pair(bending, tension, height=720):
    """The page with both coupons of a set for a notebook cell, a page each behind the tabs, the second one started at its first click (a WebGL canvas needs its size)."""
    esc = lambda p: p.replace("&", "&amp;").replace("<", "&lt;")             # noqa: E731
    return notebook_embed(PAIR % (esc(_page(bending)), esc(_page(tension))), height)
