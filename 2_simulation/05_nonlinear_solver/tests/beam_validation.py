"""Beam validation of the solver with a steel material (V10 to V12 of the derivation).

Cantilever and simply supported steel beams against Euler-Bernoulli and
Timoshenko (Cowper's shear coefficient), the bending stress against M c / I,
the near-incompressible limit (volumetric locking), one element through the
depth of a slender beam (shear locking) and the eigenvalues of the element
stiffness (spurious zero-energy modes).  Run from 10_Modeling/:

    python tests/beam_validation.py            # prints the tables, writes docs/validation_beams.md, docs/validation_beams.tex
                                               # and the figures docs/figs/beam_*.pdf (model sketches, F-w curves, convergence)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boxes import box, facet_with_normal as fwn                      # noqa: E402

from fesolver import elements as el                                   # noqa: E402
from fesolver.mesh import mesh_assembly                               # noqa: E402
from fesolver.run import assemble_and_factor, solve_load              # noqa: E402
from beam_figures import figures, latex_tables                        # noqa: E402

E_STEEL, NU_STEEL = 210000.0, 0.3
quiet = lambda *a, **k: None


def kappa(nu):
    """Cowper's shear coefficient of a rectangular section."""
    return 10 * (1 + nu) / (12 + 11 * nu)


def calibration_record(path=None):
    """Concrete and textile of the WB1.0 calibration record (04_Materials/WB1.0/material.yaml),
    with the solver's seed values where the record has none (nu, densities, spacing, layers)."""
    from fesolver.material import CONCRETE, ROVING
    rec = {**CONCRETE, **ROVING, "include": True, "source": "fesolver.material seed values"}
    path = Path(path) if path else Path(__file__).resolve().parents[2] / "04_Materials" / "WB1.0" / "material.yaml"
    try:
        import yaml
        y = yaml.safe_load(path.read_text(encoding="utf-8"))
        fe = y.get("fe_parameters", {})
        for k in ("E_c", "f_ct", "E_r"):
            if k in fe and isinstance(fe[k], dict) and "value" in fe[k]:
                rec[k] = float(fe[k]["value"])
        tex = y.get("material", {}).get("textile", {})
        if "roving_area_span" in tex:
            rec["A_warp"] = float(tex["roving_area_span"]["value"])
        if "roving_area_transverse" in tex:
            rec["A_weft"] = float(tex["roving_area_transverse"]["value"])
        rec["source"] = str(path.relative_to(path.parents[3])) + " (E_c, f_ct, E_r, roving areas) and the solver seed (nu, rho, spacing 12.7 mm, one layer)"
    except Exception as e:                                          # the record is its own repository and may be absent
        rec["source"] += f" (record not read: {type(e).__name__})"
    return rec


def homogenised(rec, h, textile=True):
    """Rule of mixtures of fesolver.material for a plate of thickness h: V_f, E, nu, f_ct."""
    Vf = rec["n_layers"] * (rec["A_warp"] / rec["l_x"] + rec["A_weft"] / rec["l_y"]) / h if textile else 0.0
    return dict(V_f=Vf, E=(1 - Vf) * rec["E_c"] + Vf * rec["E_r"], nu=rec["nu_c"], f_ct=rec["f_ct"])


def cantilever(L, b, h, P, l_e, E=E_STEEL, nu=NU_STEEL, mid_stress=True, f_ct=None):
    """Tip load P on a cantilever clamped at x = 0 (all three dofs on the end face).
    Returns tip deflection (mean u_z of the end face), Euler-Bernoulli and Timoshenko
    deflections, the bending stress at x = L/2 on the top face and M c / I there; with
    ``f_ct`` also the cracking tip load of the solver, P f_ct / sigma_1,max, against the
    analytical one, f_ct b h^2 / (6 L), the moment f_ct W at the clamp."""
    s = box(0, 0, L, 0, b, 0, h)
    mesh = mesh_assembly([s], l_e)
    sup = [dict(module=0, facet=fwn(s, [-1, 0, 0]), directions=["x", "y", "z"])]
    sysm = assemble_and_factor(mesh, {0: s}, [], sup, dict(E=E, nu=nu), quiet, solver="direct")
    f = el.facet_traction(mesh.nodes, mesh.facet_tris[(0, fwn(s, [1, 0, 0]))], [0, 0, -P / (b * h)])
    u, res, R, _ = solve_load(sysm, f)
    tip = fwn(s, [1, 0, 0])
    w = -u.reshape(-1, 3)[mesh.facet_nodes(0, tip), 2].mean()
    I, G, A = b * h ** 3 / 12, E / (2 * (1 + nu)), b * h
    w_eb = P * L ** 3 / (3 * E * I)
    w_t = w_eb + P * L / (kappa(nu) * G * A)
    out = dict(L=L, h=h, l_e=l_e, nu=nu, nodes=len(mesh.nodes), dofs=mesh.n_dofs, w=w, w_eb=w_eb, w_t=w_t,
               err_eb=w / w_eb - 1, err_t=w / w_t - 1, R=R.reshape(-1, 3).sum(axis=0), seconds=0.0)
    if mid_stress:
        S = el.gauss_stresses(mesh.nodes, mesh.tets, u, E, nu)
        sig = el.nodal_stresses(mesh.nodes, mesh.tets, S)
        X = mesh.nodes
        top = (np.abs(X[:, 2] - h) < 1e-9) & (np.abs(X[:, 0] - L / 2) < 0.26 * l_e)      # top-face nodes at midspan
        out["sig_mid"] = float(sig[top, 0].mean())
        out["sig_ref"] = float(P * (L / 2) * (h / 2) / I)
        out["err_sig"] = out["sig_mid"] / out["sig_ref"] - 1
        if f_ct is not None:
            s1 = el.principal_and_vm(sig)[0]
            k = int(np.argmax(s1))
            out.update(s1max=float(s1[k]), s1max_x=float(X[k, 0]), sig_root=float(P * L * (h / 2) / I),
                       F_cr_fe=P * f_ct / float(s1[k]), F_cr_an=f_ct * b * h ** 2 / (6 * L))
            out["F_cr_ratio"] = out["F_cr_fe"] / out["F_cr_an"]
    return out


def calibration_cantilever(l_e_over_h, textile=True, L=300.0, b=50.0, h=15.0, P=100.0, rec=None):
    """Cantilever strip of the module thickness h = 15 mm with the calibration record,
    concrete alone or homogenised with the textile; the same check as the steel one
    plus the cracking load, the end of the linear branch the solver reports."""
    rec = rec or calibration_record()
    m = homogenised(rec, h, textile)
    r = cantilever(L, b, h, P, h * l_e_over_h, E=m["E"], nu=m["nu"], f_ct=m["f_ct"])
    r.update(textile=textile, V_f=m["V_f"], E=m["E"], nu_=m["nu"], f_ct=m["f_ct"], b=b, P=P)
    return r


def simply_supported(L, b, h, p, l_e, E=E_STEEL, nu=NU_STEEL):
    """Uniform pressure p on the top of a beam on two knife-edge supports: the bottom
    edge at x = 0 pinned (x, y, z), the one at x = L on a roller (y, z)."""
    s = box(0, 0, L, 0, b, 0, h)
    mesh = mesh_assembly([s], l_e)
    f_b = s["faces"][fwn(s, [0, 0, -1])]
    edges = [(f_b[k], f_b[(k + 1) % 4]) for k in range(4)]
    at = lambda x: next(e for e in edges if abs(s["X"][e[0]][0] - x) < 1e-9 and abs(s["X"][e[1]][0] - x) < 1e-9)
    sup = [dict(module=0, edge=list(at(0.0)), directions=["x", "y", "z"]), dict(module=0, edge=list(at(L)), directions=["y", "z"])]
    sysm = assemble_and_factor(mesh, {0: s}, [], sup, dict(E=E, nu=nu), quiet, solver="direct")
    f = el.facet_traction(mesh.nodes, mesh.facet_tris[(0, fwn(s, [0, 0, 1]))], [0, 0, -p])
    u, res, R, _ = solve_load(sysm, f)
    X = mesh.nodes
    d = np.abs(X[:, 0] - L / 2)
    mid = d <= d.min() + 1e-9                                                           # the nodes nearest to midspan, all over the section
    w = -u.reshape(-1, 3)[mid, 2].mean()
    q = p * b
    I, G, A = b * h ** 3 / 12, E / (2 * (1 + nu)), b * h
    w_eb = 5 * q * L ** 4 / (384 * E * I)
    w_t = w_eb + q * L ** 2 / (8 * kappa(nu) * G * A)
    return dict(L=L, h=h, l_e=l_e, nu=nu, nodes=len(mesh.nodes), dofs=mesh.n_dofs, w=w, w_eb=w_eb, w_t=w_t,
                err_eb=w / w_eb - 1, err_t=w / w_t - 1, R=R.reshape(-1, 3).sum(axis=0), F=q * L)


def patch_strains(E=E_STEEL, nu=NU_STEEL, sigma0=2.0):
    """One block under a uniform traction sigma0 (the patch test of V1): the strains at
    every Gauss point and node must be eps_xx = sigma0/E, eps_yy = eps_zz = -nu sigma0/E,
    no shear, to rounding."""
    s = box(0, 0, 20, 0, 20, 0, 20)
    mesh = mesh_assembly([s], 7.0)
    sup = [dict(module=0, facet=fwn(s, [-1, 0, 0]), directions=["x"]), dict(module=0, facet=fwn(s, [0, -1, 0]), directions=["y"]),
           dict(module=0, facet=fwn(s, [0, 0, -1]), directions=["z"])]
    sysm = assemble_and_factor(mesh, {0: s}, [], sup, dict(E=E, nu=nu), quiet, solver="direct")
    f = el.facet_traction(mesh.nodes, mesh.facet_tris[(0, fwn(s, [1, 0, 0]))], [sigma0, 0, 0])
    u, res, R, _ = solve_load(sysm, f)
    Eg = el.gauss_strains(mesh.nodes, mesh.tets, u)
    En = el.nodal_stresses(mesh.nodes, mesh.tets, Eg)
    ref = np.array([sigma0 / E, -nu * sigma0 / E, -nu * sigma0 / E, 0, 0, 0])
    e1, e3 = el.principal_strains(En)
    return dict(exx=ref[0], gauss_err=float(np.abs(Eg - ref).max()), nodal_err=float(np.abs(En - ref).max()),
                e1_err=float(np.abs(e1 - ref[0]).max()), e3_err=float(np.abs(e3 - ref[1]).max()))


def stress_strain_profiles(L=400.0, b=20.0, h=20.0, P=1000.0, l_e=5.0, E=E_STEEL, nu=NU_STEEL):
    """Stresses and strains of the steel cantilever against beam theory, pointwise at the
    nodes of a band around x = L/2 and along the top fibre.

    sigma_xx = M(x) z'/I with M = P (L - x) and z' = z - h/2 (tension on top under the
    downward tip load), eps_xx = sigma_xx / E, eps_yy = eps_zz = -nu eps_xx, tau_xz =
    (3V/2A)(1 - (2z'/h)^2) with V = P (Jourawski), sigma_1 and sigma_vM on the top fibre
    equal to sigma_xx there.  Returns the profiles and the fitted ratios."""
    s = box(0, 0, L, 0, b, 0, h)
    mesh = mesh_assembly([s], l_e)
    sup = [dict(module=0, facet=fwn(s, [-1, 0, 0]), directions=["x", "y", "z"])]
    sysm = assemble_and_factor(mesh, {0: s}, [], sup, dict(E=E, nu=nu), quiet, solver="direct")
    f = el.facet_traction(mesh.nodes, mesh.facet_tris[(0, fwn(s, [1, 0, 0]))], [0, 0, -P / (b * h)])
    u, res, R, _ = solve_load(sysm, f)
    Sg = el.gauss_stresses(mesh.nodes, mesh.tets, u, E, nu)
    sig = el.nodal_stresses(mesh.nodes, mesh.tets, Sg)
    eps = el.nodal_stresses(mesh.nodes, mesh.tets, el.gauss_strains(mesh.nodes, mesh.tets, u))
    s1, s3, vm = el.principal_and_vm(sig)
    X = mesh.nodes
    I, A = b * h ** 3 / 12, b * h
    # the shear stress where it is computed: Gauss points in the band, against Jourawski at their own z
    Xg = np.einsum("ga,tak->tgk", np.array([el.tet10_N(xi) for xi in el.GP]), mesh.nodes[mesh.tets])       # (T, 4, 3)
    gb = np.abs(Xg[:, :, 0] - L / 2) <= 0.5 * l_e
    zg = Xg[:, :, 2][gb] - h / 2
    txz_g, txz_g_an = Sg[:, :, 5][gb], -(3 * P / (2 * A)) * (1 - (2 * zg / h) ** 2)
    band = np.abs(X[:, 0] - L / 2) <= 0.26 * l_e
    zp = X[band, 2] - h / 2
    M = P * (L - X[band, 0])
    sxx_an = M * zp / I
    txz_an = -(3 * P / (2 * A)) * (1 - (2 * zp / h) ** 2)                   # downward tip load: V = -P on a section with outward normal +x
    exx_an, eyy_an = sxx_an / E, -nu * sxx_an / E
    ratio = lambda fe, an: float(np.dot(fe, an) / np.dot(an, an))              # least-squares factor fe = ratio * an
    rms = lambda fe, an: float(np.sqrt(np.mean((fe - an) ** 2)) / np.abs(an).max())
    sxx, exx, eyy, txz = sig[band, 0], eps[band, 0], eps[band, 1], sig[band, 5]
    sign_t = 1.0 if np.dot(txz, txz_an) >= 0 else -1.0
    # Jourawski is the mean over the width: average the nodal shear stress over y at every node level z'
    lev = np.round(zp, 6)
    levels = np.unique(lev)
    txz_mean = np.array([txz[lev == z].mean() for z in levels])
    txz_mean_an = -(3 * P / (2 * A)) * (1 - (2 * levels / h) ** 2)

    top = band & (np.abs(X[:, 2] - h) < 1e-9)
    top_an = P * (L - X[top, 0]) * (h / 2) / I
    fibre = (np.abs(X[:, 2] - h) < 1e-9) & (np.abs(X[:, 1] - b / 2) <= 0.26 * l_e)   # the top fibre along x at mid-width
    order = np.argsort(X[fibre, 0])
    out = dict(L=L, b=b, h=h, P=P, l_e=l_e, dofs=mesh.n_dofs, E=E, nu=nu,
               band=dict(z=zp, x=X[band, 0], sxx=sxx, sxx_an=sxx_an, exx=exx, exx_an=exx_an, eyy=eyy, eyy_an=eyy_an, txz=txz, txz_an=txz_an, s1=s1[band], vm=vm[band]),
               fibre=dict(x=X[fibre, 0][order], sxx=sig[fibre, 0][order], sxx_an=(P * (L - X[fibre, 0]) * (h / 2) / I)[order]),
               sxx_ratio=ratio(sxx, sxx_an), sxx_rms=rms(sxx, sxx_an),
               exx_ratio=ratio(exx, exx_an), eyy_ratio=ratio(eyy, eyy_an),
               txz_sign=sign_t, txz_ratio=ratio(txz, txz_an), txz_rms=rms(txz, txz_an),
               txz_max_fe=float(np.abs(txz).max()), txz_max_an=float(3 * P / (2 * A)),
               txz_levels=levels, txz_mean=txz_mean, txz_mean_an=txz_mean_an,
               txz_mean_ratio=ratio(txz_mean, txz_mean_an), txz_mean_rms=rms(txz_mean, txz_mean_an),
               gauss=dict(z=zg, txz=txz_g, txz_an=txz_g_an), txz_gauss_ratio=ratio(txz_g, txz_g_an), txz_gauss_rms=rms(txz_g, txz_g_an),
               s1_top_ratio=ratio(s1[top], top_an), vm_top_ratio=ratio(vm[top], top_an),
               poisson_fe=float(-np.dot(eyy[np.abs(zp) > h / 4], exx[np.abs(zp) > h / 4]) / np.dot(exx[np.abs(zp) > h / 4], exx[np.abs(zp) > h / 4])))
    return out


def element_eigenvalues(distorted=False):
    """Eigenvalues of one TET10 stiffness matrix with the four-point rule: six zero
    (rigid-body) modes and 24 positive ones mean no spurious zero-energy modes."""
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    if distorted:
        corners = np.array([[0, 0, 0], [2.0, 0.1, 0], [0.3, 1.0, 0.2], [0.2, 0.4, 0.7]], float)
    pairs = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]                         # gmsh mid-edge order
    nodes = np.vstack([corners] + [0.5 * (corners[a] + corners[b]) for a, b in pairs])
    K = el.stiffness(nodes, np.arange(10)[None, :], E_STEEL, NU_STEEL).toarray()
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    return w


def main(write=True):
    t0 = time.time()
    rows = []
    print("cantilever, steel E = 210000 MPa, nu = 0.3, b = h = 20 mm, P = 1 kN; errors against Timoshenko (Cowper kappa) and Euler-Bernoulli")
    print(f"{'L/h':>5} {'l_e/h':>6} {'dofs':>7} {'w [mm]':>10} {'w_T':>10} {'err_T':>8} {'err_EB':>8} {'sig_mid':>9} {'Mc/I':>9} {'err_sig':>8}")
    cant = []
    for Lh in (5, 10, 20, 40):
        for leh in ((1.0, 0.5, 0.25) if Lh <= 20 else (1.0, 0.5)):
            r = cantilever(20.0 * Lh, 20.0, 20.0, 1000.0, 20.0 * leh)
            cant.append(r)
            print(f"{Lh:5d} {leh:6.2f} {r['dofs']:7d} {r['w']:10.5f} {r['w_t']:10.5f} {100 * r['err_t']:7.2f}% {100 * r['err_eb']:7.2f}% {r['sig_mid']:9.3f} {r['sig_ref']:9.3f} {100 * r['err_sig']:7.2f}%")
    print("\nsimply supported, uniform pressure 0.1 MPa on the top, knife-edge supports on the bottom edges")
    print(f"{'L/h':>5} {'l_e/h':>6} {'dofs':>7} {'w [mm]':>10} {'w_T':>10} {'err_T':>8} {'err_EB':>8} {'sum R_z / F':>12}")
    ss = []
    for Lh in (10, 20):
        for leh in (1.0, 0.5):
            r = simply_supported(20.0 * Lh, 20.0, 20.0, 0.1, 20.0 * leh)
            ss.append(r)
            print(f"{Lh:5d} {leh:6.2f} {r['dofs']:7d} {r['w']:10.5f} {r['w_t']:10.5f} {100 * r['err_t']:7.2f}% {100 * r['err_eb']:7.2f}% {r['R'][2] / r['F']:12.6f}")
    print("\nvolumetric locking: cantilever L/h = 10, nu towards 0.5; error against Timoshenko with kappa(nu)")
    print(f"{'nu':>6} {'l_e/h':>6} {'w [mm]':>10} {'w_T':>10} {'err_T':>8}")
    lock = []
    for nu in (0.3, 0.45, 0.49, 0.499):
        for leh in ((1.0, 0.5, 0.25) if nu == 0.499 else (1.0, 0.5)):
            r = cantilever(200.0, 20.0, 20.0, 1000.0, 20.0 * leh, nu=nu, mid_stress=False)
            lock.append(r)
            print(f"{nu:6.3f} {leh:6.2f} {r['w']:10.5f} {r['w_t']:10.5f} {100 * r['err_t']:7.2f}%")
    rec = calibration_record()
    print(f"\ncantilever with the calibration record ({rec['source']}): E_c = {rec['E_c']:g}, nu = {rec['nu_c']}, f_ct = {rec['f_ct']}, "
          f"E_r = {rec['E_r']:g}, rovings {rec['A_warp']}/{rec['A_weft']} mm2 at {rec['l_x']} mm, {rec['n_layers']} layer; strip b = 50, h = 15, L = 300 mm, P = 100 N")
    print(f"{'textile':>8} {'l_e/h':>6} {'V_f %':>6} {'E hom':>7} {'w [mm]':>9} {'w_T':>9} {'err_T':>8} {'err_sig':>8} {'s1max':>7} {'Mc/I root':>9} {'F_cr FE':>8} {'F_cr an':>8} {'ratio':>6}")
    calib = []
    for textile in (False, True):
        for leh in (1.0, 0.5):
            r = calibration_cantilever(leh, textile, rec=rec)
            calib.append(r)
            print(f"{str(textile):>8} {leh:6.2f} {100 * r['V_f']:6.2f} {r['E']:7.0f} {r['w']:9.5f} {r['w_t']:9.5f} {100 * r['err_t']:7.2f}% {100 * r['err_sig']:7.2f}% {r['s1max']:7.3f} {r['sig_root']:9.3f} {r['F_cr_fe']:8.2f} {r['F_cr_an']:8.2f} {r['F_cr_ratio']:6.3f}")
    print("\nstresses and strains: the patch block and the steel cantilever L/h = 20 at x = L/2 (pointwise, least-squares factor FE/analytical)")
    patch = patch_strains()
    print(f"  patch block: eps_xx = {patch['exx']:.3e}, largest strain error at the Gauss points {patch['gauss_err']:.1e}, at the nodes {patch['nodal_err']:.1e}, principal strains {max(patch['e1_err'], patch['e3_err']):.1e}")
    print(f"{'l_e/h':>6} {'dofs':>7} {'sxx':>8} {'rms':>7} {'exx':>8} {'eyy':>8} {'nu_fe':>6} {'txz nodal':>9} {'rms':>7} {'txz Gauss':>9} {'rms':>7} {'s1 top':>8} {'vM top':>8}")
    prof = []
    for leh in (0.5, 0.25):
        r = stress_strain_profiles(l_e=20.0 * leh)
        prof.append(r)
        print(f"{leh:6.2f} {r['dofs']:7d} {100 * (r['sxx_ratio'] - 1):+7.2f}% {100 * r['sxx_rms']:6.2f}% {100 * (r['exx_ratio'] - 1):+7.2f}% {100 * (r['eyy_ratio'] - 1):+7.2f}% {r['poisson_fe']:6.3f} {100 * (r['txz_mean_ratio'] - 1):+8.2f}% {100 * r['txz_mean_rms']:6.2f}% {100 * (r['txz_gauss_ratio'] - 1):+8.2f}% {100 * r['txz_gauss_rms']:6.2f}% {100 * (r['s1_top_ratio'] - 1):+7.2f}% {100 * (r['vm_top_ratio'] - 1):+7.2f}%")
    print("\nspurious modes: eigenvalues of one TET10 stiffness matrix (four-point rule)")
    eig = {}
    for name, dist in (("regular", False), ("distorted", True)):
        w = element_eigenvalues(dist)
        n0 = int(np.sum(w < 1e-9 * w.max()))
        eig[name] = dict(zero=n0, smallest_positive=float(np.sort(w)[6]), largest=float(w.max()), ratio=float(np.sort(w)[6] / w.max()))
        print(f"  {name:9s}: {n0} zero eigenvalues (rigid-body modes), smallest positive / largest = {eig[name]['ratio']:.3e}")
    print(f"\n{time.time() - t0:.0f} s")
    if write:
        out = Path(__file__).resolve().parents[1] / "docs" / "validation_beams.md"
        lines = ["# Beam validation of the solver (steel, E = 210000 MPa, ν = 0.3)", "",
                 f"Generated by `tests/beam_validation.py` on {time.strftime('%Y-%m-%d')}. Ten-node tetrahedra, four-point rule, direct solver.", "",
                 "## Cantilever, tip load 1 kN, b = h = 20 mm, clamped end face", "",
                 "| L/h | l_e/h | dofs | w [mm] | Timoshenko [mm] | error vs Timoshenko | error vs Euler–Bernoulli | σ_xx at L/2, top [MPa] | M c/I [MPa] | error |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in cant:
            lines.append(f"| {r['L'] / r['h']:.0f} | {r['l_e'] / r['h']:.2f} | {r['dofs']} | {r['w']:.5f} | {r['w_t']:.5f} | {100 * r['err_t']:+.2f} % | {100 * r['err_eb']:+.2f} % | {r['sig_mid']:.3f} | {r['sig_ref']:.3f} | {100 * r['err_sig']:+.2f} % |")
        lines += ["", "## Simply supported, uniform pressure 0.1 MPa, knife-edge supports on the bottom edges (pinned at x = 0, roller at x = L)", "",
                  "| L/h | l_e/h | dofs | w_mid [mm] | Timoshenko [mm] | error vs Timoshenko | error vs Euler–Bernoulli | Σ R_z / F |", "|---|---|---|---|---|---|---|---|"]
        for r in ss:
            lines.append(f"| {r['L'] / r['h']:.0f} | {r['l_e'] / r['h']:.2f} | {r['dofs']} | {r['w']:.5f} | {r['w_t']:.5f} | {100 * r['err_t']:+.2f} % | {100 * r['err_eb']:+.2f} % | {r['R'][2] / r['F']:.6f} |")
        lines += ["", "## Volumetric locking: cantilever L/h = 10 with ν towards 0.5", "",
                  "| ν | l_e/h | w [mm] | Timoshenko [mm] | error |", "|---|---|---|---|---|"]
        for r in lock:
            lines.append(f"| {r['nu']} | {r['l_e'] / r['h']:.2f} | {r['w']:.5f} | {r['w_t']:.5f} | {100 * r['err_t']:+.2f} % |")
        lines += ["", f"## Cantilever with the calibration record ({rec['source']})", "",
                  f"Strip b = 50 mm, h = 15 mm, L = 300 mm, tip load 100 N; concrete E_c = {rec['E_c']:g} MPa, ν = {rec['nu_c']}, f_ct = {rec['f_ct']} MPa; textile E_r = {rec['E_r']:g} MPa, rovings {rec['A_warp']} / {rec['A_weft']} mm² at {rec['l_x']} mm, {rec['n_layers']} layer, rule of mixtures. F_cr,an = f_ct b h²/(6 L) is the analytical cracking tip load, F_cr,FE = P f_ct/σ_1,max the solver's estimate (σ_1,max at the clamp).", "",
                  "| textile | l_e/h | V_f [%] | E_hom [MPa] | w [mm] | Timoshenko [mm] | error | σ_xx error at L/2 | σ_1,max [MPa] | M c/I at the clamp [MPa] | F_cr,FE [N] | F_cr,an [N] | ratio |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in calib:
            lines.append(f"| {'yes' if r['textile'] else 'no'} | {r['l_e'] / r['h']:.2f} | {100 * r['V_f']:.2f} | {r['E']:.0f} | {r['w']:.5f} | {r['w_t']:.5f} | {100 * r['err_t']:+.2f} % | {100 * r['err_sig']:+.2f} % | {r['s1max']:.3f} | {r['sig_root']:.3f} | {r['F_cr_fe']:.1f} | {r['F_cr_an']:.1f} | {r['F_cr_ratio']:.3f} |")
        lines += ["", "## Stresses and strains", "",
                  f"Patch block under a uniform traction: ε_xx = σ₀/E = {patch['exx']:.3e}, ε_yy = ε_zz = −ν ε_xx; largest error of any strain component {patch['gauss_err']:.1e} at the Gauss points and {patch['nodal_err']:.1e} at the nodes (exact to rounding).", "",
                  "Steel cantilever L/h = 20 at the section x = L/2 (band of one quarter element size), pointwise against beam theory: σ_xx = M z'/I, ε_xx = σ_xx/E, ε_yy = −ν ε_xx, τ_xz = (3V/2A)(1 − (2z'/h)²); least-squares factor FE/analytical minus one, RMS residual relative to the largest analytical value.", "",
                  "| l_e/h | dofs | σ_xx | RMS | ε_xx | ε_yy | ν from ε_yy/ε_xx | τ_xz nodal, mean over the width | RMS | τ_xz at the Gauss points | RMS | σ_1 top | σ_vM top |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in prof:
            lines.append(f"| {r['l_e'] / r['h']:.2f} | {r['dofs']} | {100 * (r['sxx_ratio'] - 1):+.2f} % | {100 * r['sxx_rms']:.2f} % | {100 * (r['exx_ratio'] - 1):+.2f} % | {100 * (r['eyy_ratio'] - 1):+.2f} % | {r['poisson_fe']:.3f} | {100 * (r['txz_mean_ratio'] - 1):+.2f} % | {100 * r['txz_mean_rms']:.2f} % | {100 * (r['txz_gauss_ratio'] - 1):+.2f} % | {100 * r['txz_gauss_rms']:.2f} % | {100 * (r['s1_top_ratio'] - 1):+.2f} % | {100 * (r['vm_top_ratio'] - 1):+.2f} % |")
        lines += ["", "## Spurious modes: eigenvalues of one element stiffness matrix", "",
                  "| element | zero eigenvalues | smallest positive / largest |", "|---|---|---|"]
        for name, e in eig.items():
            lines.append(f"| {name} | {e['zero']} | {e['ratio']:.3e} |")
        lines += ["", "Six zero eigenvalues are the rigid-body modes; no further zero-energy (hourglass) mode exists, since the four-point rule integrates the quadratic integrand of the straight-sided TET10 exactly (full integration).", ""]
        out.write_text("\n".join(lines), encoding="utf-8")
        print("wrote", out)
        docs = Path(__file__).resolve().parents[1] / "docs"
        latex_tables(cant, ss, lock, eig, docs / "validation_beams.tex", calib, rec, prof, patch)
        figures(cant, ss, lock, docs / "figs", calib, rec, prof)
        print(f"{time.time() - t0:.0f} s with the figures")
    return cant, ss, lock, eig, calib, prof, patch


if __name__ == "__main__":
    main()
