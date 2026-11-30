"""Parametric analysis of the material on the two coupons (notebook cg_solver_fe, Section 5.5; user, 29 Oct 2026:
"do a parametric analysis of the material parameter, concrete and reinforcement. It should match the tension and
the 3pbt coupon really good. the wccm10 just not 100%").

The material: M7 through module_calibration.m7_constants with E 33 500 MPa (prisms) and f_c 89.5 MPa (cylinders)
measured, the tensile strength f_t and the fracture energy G_F varied; the rovings' modulus E_r varied with the
rupture switched off, f_ru found last from the failure strains. The misfit of a coupon is the rms against the tests'
mean over the mean's largest force: tension to 1.22 % (the end of the mean), bending to 42.8 mm (the first failure).

constants(f_ts, G_Fs): the M7 constants of the grid in parallel, into module_calibration's cache
tension(recalculate=False): the point law (18) on the grid FT x GT x ET -> outputs/material_study/tension.json
bending(points, recalculate=False): the 3-D bending coupon for (f_t, G_F, E_r) points, 9 at a time on one thread
    each (about 5 min a batch) -> outputs/material_study/bend/
analyse(): both misfits on the bending runs, the material at the least largest misfit, f_ru from the failure strains
    -> outputs/material_study/best.json
use(law): "m7" (default) or "c2", Cementitious2 with Hordijk's softening (user, 29 Oct 2026: "and for the Cem2?"),
    its own grids and outputs/material_study_c2/; the functions taking best switch to its law"""
import itertools, json, os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent                   # outputs/
STUDY = HERE / "material_study"
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
import identify_point as ip                               # noqa: E402  the point law and the tension mean
from module_study import hms, show                        # noqa: E402  a computation time as 0h30m20s, a table
import module_calibration as mc                           # noqa: E402  the M7 constants of (E, f_t, f_c, G_F)
E_C, F_C = 33500.0, 89.5                                  # measured: prisms, cylinders
# Both laws equivalent (docs/material_equivalence.md, user 30 Oct 2026: "all material parameters and caps should be
# identical or equivalent"): M7's k1, c17, h0 fitted at the band where it runs (the point law's H_POINT, the coupon's
# mean element band), Cementitious2's compression that of the equivalent M7, its band M7's, ATENA's one-law rules off.
A_c, A_f = ip.A_c, ip.A_f
H_POINT = json.load(open(HERE / "point_identification.json"))["m7"]["h_point"]   # the mean crack spacing, the band of the point
FT = (1.5, 2.0, 2.5, 2.81, 3.5, 4.0, 5.0, 6.0)                # the tension grid
GT = (0.03, 0.05, 0.08, 0.12, 0.164, 0.25, 0.4, 0.6, 0.8, 1.0)
ET = tuple(range(90000, 230001, 5000))
KC = STUDY / "k1c17.json"                                 # k1, c17 per f_t and the (f_t, G_F) out of reach
LAW = "m7"
LAWS = dict(m7=dict(name="M7", study="material_study", GT=tuple(sorted(GT + (0.9,))), FB=(2.81, 4.0, 5.0), GB=(0.164, 0.25, 0.4, 0.6, 0.8, 0.9),
                    EB=(110000, 125000, 140000, 155000)),     # G_F 0.9 for the common material (29 Oct 2026); 1.0 is out of M7's reach at 2.81
            c2=dict(name="Cementitious2", study="material_study_c2", GT=GT + (1.25, 1.5), FB=(2.81, 4.0, 5.0), GB=(0.25, 0.4, 0.6, 0.8, 1.0, 1.25), EB=(110000, 125000, 140000, 155000)))


def use(law):
    """The law of the study: its grids, its folder."""
    global LAW, STUDY, GT, FB, GB, EB
    c = LAWS[law]; LAW = law
    STUDY, GT, FB, GB, EB = HERE / c["study"], c["GT"], c["FB"], c["GB"], c["EB"]


def _key(f_t, G_F):
    return "%.1f_%.4f_%.2f_%.5f" % (E_C, f_t, F_C, G_F)


def _k1c17(f_t):
    from scipy.optimize import least_squares
    res = lambda q: [(mc._strengths(E_C, q[0], q[1], F_C)[0] - f_t) / f_t, (mc._strengths(E_C, q[0], q[1], F_C)[1] - F_C) / F_C]   # noqa: E731
    r = None
    for x0 in ([6.5e-4, 0.2], [1.5e-4, 1.0]):            # the two branches of m7_constants
        r_ = least_squares(res, x0, bounds=([2e-5, 0.05], [2e-3, 10.0]), x_scale=[1e-4, 1.0], diff_step=[0.02, 0.02], xtol=1e-6, ftol=1e-6)
        r = r_ if r is None or r_.cost < r.cost else r
        if r.cost < 1e-8:
            break
    return f_t, (float(r.x[0]), float(r.x[1]))


def _h0(a):
    from scipy.optimize import brentq
    f_t, G_F, k1, c17 = a
    try:
        h0 = float(np.exp(brentq(lambda lh: mc._energy(E_C, k1, c17, F_C, np.exp(lh)) - G_F, np.log(1.0), np.log(5000.0), xtol=1e-3)))
    except ValueError:                                    # G_F out of reach: the softening runs past the 2 % of the energy check
        return _key(f_t, G_F), None
    return _key(f_t, G_F), [k1, c17, h0]


def reachable(f_t, G_F):
    if LAW == "c2":
        return True
    return mc.m7_band(E_C, f_t, F_C, G_F, H_POINT) is not None


def constants(f_ts, G_Fs, procs=9):
    """M7's constants at the band of the point law for the grid f_ts x G_Fs, in parallel (module_calibration.prepare);
    nothing for Cementitious2 (its point law has no compression)."""
    if LAW == "c2":
        return
    mc.prepare([(E_C, float(f), F_C, float(g), H_POINT, False) for f, g in itertools.product(f_ts, G_Fs)], procs)
    return
    STUDY.mkdir(exist_ok=True)
    cache = json.load(open(mc.CACHE)) if mc.CACHE.exists() else {}
    side = json.load(open(KC)) if KC.exists() else {"k1c17": {}, "out_of_reach": []}
    todo = [(f, g) for f, g in itertools.product(f_ts, G_Fs) if _key(f, g) not in cache and _key(f, g) not in side["out_of_reach"]]
    if not todo:
        return
    os.environ["OMP_NUM_THREADS"] = "1"
    kc = {float(f): tuple(v) for f, v in side["k1c17"].items()}
    for f in sorted({f for f, _ in todo} - set(kc)):      # k1, c17 of an f_t already in the cache
        hit = next((v for k, v in cache.items() if k.startswith("%.1f_%.4f_%.2f_" % (E_C, f, F_C))), None)
        if hit:
            kc[f] = (hit[0], hit[1])
    with Pool(procs) as p:
        kc.update(dict(p.map(_k1c17, sorted({f for f, _ in todo} - set(kc)))))
        side["k1c17"] = {"%g" % f: list(v) for f, v in kc.items()}; json.dump(side, open(KC, "w"), indent=1)
        res = p.map(_h0, [(f, g) + tuple(kc[f]) for f, g in todo])
    cache = json.load(open(mc.CACHE)) if mc.CACHE.exists() else {}
    cache.update({k: v for k, v in res if v is not None}); json.dump(cache, open(mc.CACHE, "w"), indent=1)
    side["out_of_reach"] = sorted(set(side["out_of_reach"]) | {k for k, v in res if v is None}); json.dump(side, open(KC, "w"), indent=1)


def sigma_c(f_t, G_F, eps):
    """The concrete stress of the point (band H_POINT) at the strains eps: M7, or Cementitious2's Hordijk softening
    over w_c = 5.14 G_F/f_t (identify_point.F_c2)."""
    if LAW == "c2":
        eps = np.asarray(eps, float); e_cr = f_t / E_C
        return np.where(eps <= e_cr, E_C * eps, f_t * ip.hordijk((eps - e_cr) * H_POINT / (5.14 * G_F / f_t)))
    q = mc.m7_band(E_C, f_t, F_C, G_F, H_POINT)              # the constants at the band of the point
    return ip.sigma_m7(np.asarray(eps, float), E_C, q["k1"], q["c17"], q["h0"], H_POINT)


def tension_mean(E_r):
    g, Fm, _ = ip.mean_curve(list(ip.REF["tension"].values()), "eps", "F_N", E_c=E_C, E_r=E_r)
    return g, Fm


def tension(recalculate=False, law=None):
    """The relative rms of the point law against the tension mean on the grid FT x GT x ET (rupture off)."""
    if law:
        use(law)
    out = STUDY / "tension.json"
    if out.exists() and not recalculate:
        return json.load(open(out))
    STUDY.mkdir(exist_ok=True)
    t0 = time.time()
    constants(FT, GT)
    e = np.linspace(0.0, 0.0125, 501)
    rel = np.zeros((len(FT), len(GT), len(ET)))
    means = {E_r: tension_mean(E_r) for E_r in ET}
    for i, f_t in enumerate(FT):
        for j, G_F in enumerate(GT):
            if not reachable(f_t, G_F):
                rel[i, j, :] = np.nan; continue
            s = np.r_[0.0, sigma_c(f_t, G_F, e[1:])]
            for k, E_r in enumerate(ET):
                g, Fm = means[E_r]
                F = A_c * np.interp(g, e, s) + A_f * E_r * g
                rel[i, j, k] = np.sqrt(np.mean((F - Fm) ** 2)) / Fm.max()
    T = dict(f_t=FT, G_F=GT, E_r=ET, rel=np.where(np.isnan(rel), None, rel).tolist(), dt_s=time.time() - t0)
    json.dump(T, open(out, "w"), indent=1)
    return T


FB, GB, EB = (LAWS["m7"][k] for k in ("FB", "GB", "EB"))     # the bending grid, about the tension's valley
GT = LAWS["m7"]["GT"]


def coupon_band(geo=None):
    """The element bands of the bending coupon's mesh (run_bending.py bandonly): the mean and the knots of the fits,
    cached in material_study/band[_<geo>].json; geo a geometry file of run_bending.py (another mesh), else the default."""
    f = HERE / "material_study" / ("band%s.json" % ("_" + Path(geo).stem if geo else ""))
    if f.exists():
        return json.load(open(f))
    out = subprocess.run([sys.executable, str(HERE / "run_bending.py"), "1.0", "40", "30", "60", "iter", "10", "band.json", "4", "bandonly"]
                         + (["geo=%s" % geo] if geo else []), cwd=_paths.SOLVER, capture_output=True, text=True).stdout
    b = json.loads(out.strip().splitlines()[-1])
    f.parent.mkdir(exist_ok=True); json.dump(b, open(f, "w"))
    return b


def bend_path(f_t, G_F, E_r):
    return STUDY / "bend" / ("bend_ft%g_Gf%g_Er%.0f.json" % (f_t, G_F, E_r))


def bending(points=None, recalculate=False, procs=10, law=None):
    """The 3-D bending coupon with the rupture off at the points (f_t, G_F, E_r), by default the grid FB x GB x EB;
    the runs not cached go procs at a time on one thread each (run_bending.py mat=m7id|c2id ft= Gf= fc= Er= fru=1e6)."""
    if law:
        use(law)
    points = list(itertools.product(FB, GB, EB)) if points is None else points
    (STUDY / "bend").mkdir(parents=True, exist_ok=True)
    kn = coupon_band()["knots"]                           # the equivalent constants at the coupon's bands, before the runs
    mc.prepare([a for f, g in sorted({(p[0], p[1]) for p in points}) for a in mc.mesh_args(E_C, float(f), F_C, float(g), LAW, kn)])
    ok = lambda p: LAW == "c2" or all(mc.m7_band(E_C, p[0], F_C, p[1], h) is not None for h in kn)   # noqa: E731
    todo = [p for p in points if (recalculate or not bend_path(*p).exists()) and ok(p)]
    nt = str(max(1, 10 // max(1, min(procs, len(todo)))))   # one thread each when many, all threads for one run
    env = dict(os.environ, OMP_NUM_THREADS=nt, OPENBLAS_NUM_THREADS=nt, MKL_NUM_THREADS=nt, MPLBACKEND="Agg")
    run, t0 = [], time.time()
    if todo:
        print("running %d bending coupons, %d at a time (about %s) ..." % (len(todo), procs, hms(300 * np.ceil(len(todo) / procs))), flush=True)
    while todo or run:
        while todo and len(run) < procs:
            p = todo.pop(0); f_t, G_F, E_r = p; out = bend_path(*p)
            cmd = [sys.executable, str(HERE / "run_bending.py"), "1.0", "40", "30", "60", "iter", "10", str(out.relative_to(HERE)), "4", "implicit",
                   "mat=%sid" % LAW, "steps=fine", "rstrain", "Er=%r" % float(E_r), "fru=1e6", "ft=%r" % float(f_t), "Gf=%r" % float(G_F), "fc=%r" % F_C]
            cmd.append("equiv")
            run.append((p, subprocess.Popen(cmd, cwd=_paths.SOLVER, stdout=open(out.with_suffix(".log"), "w"), stderr=subprocess.STDOUT, env=env)))
        time.sleep(5)
        for p, pr in [r for r in run if r[1].poll() is not None]:
            run.remove((p, pr))
            print("f_t %g G_F %g E_r %.0f: exit %d, %s" % (p + (pr.returncode, hms(time.time() - t0))), flush=True)


W_FAIL = 50.1                                             # the bending tests' mean failure deflection [mm] (42.8, 48.9, 58.8)
E_EPS = np.linspace(0.0, 0.0125, 501)                     # the strains of the point's concrete curves


def _bend_mean():
    import coupon_study as cs
    return cs._mean_bending()


def _tension_eps_u():
    """The tension tests' failure strains (the gauge strain at the peak force)."""
    return ip.failure_strain(E_C, 125000.0)


def _surfaces():
    """The curves of the grids: the point's concrete stress on E_EPS over FT x GT inside the box of the bending grid
    (axes and values), the bending force over FB x GB x EB
    on the steps of the runs, and the largest warp strain at W_FAIL."""
    ft = tuple(f for f in FT if FB[0] <= f <= FB[-1]); gt = tuple(g for g in GT if GB[0] <= g <= GB[-1])   # the box of the bending grid
    S = np.full((len(ft), len(gt), len(E_EPS)), np.nan)
    for (i, f), (j, g) in itertools.product(enumerate(ft), enumerate(gt)):
        S[i, j] = np.r_[0.0, sigma_c(f, g, E_EPS[1:])]
    B, W, EU = None, None, np.full((len(FB), len(GB), len(EB)), np.nan)
    for (i, f), (j, g), (k, e) in itertools.product(enumerate(FB), enumerate(GB), enumerate(EB)):
        p = bend_path(f, g, e)
        if not p.exists():
            continue
        R = json.load(open(p)); w = np.r_[0.0, R["w_mm"]]
        if W is None:
            W = w; B = np.full((len(FB), len(GB), len(EB), len(w)), np.nan)
        if len(w) == len(W):
            B[i, j, k] = np.r_[0.0, R["F_N"]]; EU[i, j, k] = np.interp(W_FAIL, w, np.r_[0.0, R["eps_r"]["max"]])
    return (ft, gt, S), W, B, EU


def misfits(fs, gs, E_r, surf=None):
    """The relative rms of both coupons on the grid fs x gs at E_r, and the largest warp strain of the bending
    coupon at W_FAIL, from the grids' curves interpolated multilinearly."""
    from scipy.interpolate import RegularGridInterpolator as RGI
    S, W, B, EU = surf or _surfaces()
    fs, gs = np.atleast_1d(fs).astype(float), np.atleast_1d(gs).astype(float)
    F_, G_ = np.meshgrid(fs, gs, indexing="ij")
    g, Fm = tension_mean(E_r)
    pts = np.c_[np.repeat(F_.ravel(), len(g)), np.repeat(G_.ravel(), len(g)), np.tile(g, F_.size)]
    s = RGI(S[:2] + (E_EPS,), S[2])(pts).reshape(F_.shape + (len(g),))
    rT = np.sqrt(np.mean((A_c * s + A_f * E_r * g - Fm) ** 2, axis=-1)) / Fm.max()
    gm, Fb = _bend_mean()
    pts = np.c_[np.repeat(F_.ravel(), len(gm)), np.repeat(G_.ravel(), len(gm)), np.full(F_.size * len(gm), E_r), np.tile(gm, F_.size)]
    Fw = RGI((FB, GB, EB, W), B)(pts).reshape(F_.shape + (len(gm),))
    rB = np.sqrt(np.mean((Fw - Fb) ** 2, axis=-1)) / Fb.max()
    eu = RGI((FB, GB, EB), EU)(np.c_[F_.ravel(), G_.ravel(), np.full(F_.size, E_r)]).reshape(F_.shape)
    return rT, rB, eu


def analyse(recalculate=False, n=(23, 33, 46), law=None):
    """Both misfits on a dense grid inside FB x GB x EB, the material where the larger of the two is least (rounded
    to 0.05 MPa, 0.01 N/mm and 1 GPa), f_ru = E_r eps_u/1.01 with eps_u the mean of the tension tests' failure
    strain and the bending run's largest warp strain at W_FAIL -> material_study/best.json."""
    if law:
        use(law)
    out = STUDY / "best.json"
    if out.exists() and not recalculate:
        return json.load(open(out))
    t0 = time.time()
    surf = _surfaces()
    fs, gs, es = np.linspace(FB[0], FB[-1], n[0]), np.linspace(GB[0], GB[-1], n[1]), np.linspace(EB[0], EB[-1], n[2])
    rT, rB, eu = (np.stack(a, axis=-1) for a in zip(*(misfits(fs, gs, e, surf) for e in es)))
    worst = np.fmax(rT, rB); i, j, k = np.unravel_index(np.nanargmin(worst), worst.shape)
    f_t, G_F, E_r = round(round(fs[i] / 0.05) * 0.05, 2), round(gs[j], 2), round(es[k] / 1000) * 1000.0
    eu_T, eu_tests = _tension_eps_u(); eps_u = 0.5 * (eu_T + eu[i, j, k])
    best = dict(law=LAW, f_t=f_t, G_F=G_F, E_r=E_r, f_ru=round(E_r * eps_u / 1.01, 1), E=E_C, f_c=F_C, eps_u=eps_u, eps_u_tension=eu_T,
                eps_u_tension_tests=eu_tests, eps_r_bending_at_fail=float(eu[i, j, k]), rel_tension=float(rT[i, j, k]),
                rel_bending=float(rB[i, j, k]), grid=dict(f_t=fs.tolist(), G_F=gs.tolist(), E_r=es.tolist()),
                rel_T=rT.tolist(), rel_B=rB.tolist(), dt_s=time.time() - t0)
    json.dump(best, open(out, "w"))
    return best


def verify(best):
    """The found material run directly: the point law and the bending coupon at (f_t, G_F, E_r), rupture off; the
    misfits and f_ru from this run written into best.json."""
    use(best.get("law", "m7"))
    f_t, G_F, E_r = best["f_t"], best["G_F"], best["E_r"]
    bending([(f_t, G_F, E_r)])
    g, Fm = tension_mean(E_r)
    F = A_c * np.r_[0.0, sigma_c(f_t, G_F, g[1:])] + A_f * E_r * g
    R = json.load(open(bend_path(f_t, G_F, E_r))); w = np.r_[0.0, R["w_mm"]]
    gm, Fb = _bend_mean()
    eu_B = float(np.interp(W_FAIL, w, np.r_[0.0, R["eps_r"]["max"]]))
    eps_u = 0.5 * (best["eps_u_tension"] + eu_B)
    best.update(verified=dict(rel_tension=float(np.sqrt(np.mean((F - Fm) ** 2)) / Fm.max()),
                              rel_bending=float(np.sqrt(np.mean((np.interp(gm, w, np.r_[0.0, R["F_N"]]) - Fb) ** 2)) / Fb.max()),
                              eps_r_bending_at_fail=eu_B),
                eps_u=eps_u, f_ru=round(E_r * eps_u / 1.01, 1))
    json.dump(best, open(STUDY / "best.json", "w"))
    return best


def material(best=None):
    """The found material as the dictionary of the notebook (keys of module_study.KEYS)."""
    b = best or json.load(open(STUDY / "best.json"))
    m = dict(law=b.get("law", "m7"), set="common" if b.get("common") else "own", E=b["E"], f_t=b["f_t"], f_c=b["f_c"], G_F=b["G_F"], E_r=b["E_r"], f_ru=b["f_ru"])
    m["equiv"] = True                                     # both laws equivalent: carried into the runs (flag equiv) and their cache names
    return m


def plot(best=None, common=None):
    """Left, the least misfit of each coupon over f_t and G_F at each E_r, and of the larger of the two; middle, the
    misfits over f_t and G_F at the found E_r; right, over E_r and G_F at the found f_t; common (a view): the common
    material marked and tabled beside the law's own."""
    import matplotlib.pyplot as plt
    b = best or json.load(open(STUDY / "best.json"))
    use(b.get("law", "m7"))
    fs, gs, es = (np.asarray(b["grid"][k]) for k in ("f_t", "G_F", "E_r"))
    rT, rB = 100 * np.asarray(b["rel_T"]), 100 * np.asarray(b["rel_B"]); rW = np.fmax(rT, rB)
    k = int(np.argmin(np.abs(es - b["E_r"]))); i = int(np.argmin(np.abs(fs - b["f_t"])))
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1.1, 1, 1]), layout="constrained")
    a = ax[0]
    for r, c, lab in ((rT, "#1565c0", "tension coupon"), (rB, "#c62828", "bending coupon"), (rW, "black", "the larger of the two, least")):
        a.plot(es / 1e3, r.min(axis=(0, 1)), c=c, lw=2.0 if c == "black" else 1.6, label=lab)
    a.axvline(b["E_r"] / 1e3, c="#757575", ls=":", lw=1.2)
    a.set_xlabel("$E_r$ [GPa]"); a.set_ylabel("rms / largest force of the mean [%]"); a.set_ylim(bottom=0)
    a.set_title("least misfit over $f_t$ and $G_F$ at each $E_r$", fontsize=10); a.legend(fontsize=8)
    lev = (2, 3, 4, 5, 7.5, 10, 15)
    for a, X, Y, xl, yl, ZW, ZT, ZB, pt, tt in (
            (ax[1], gs, fs, "$G_F$ [N/mm]", "$f_t$ [MPa]", rW[:, :, k], rT[:, :, k], rB[:, :, k], (b["G_F"], b["f_t"]), "$E_r$ = %.0f GPa" % (b["E_r"] / 1e3)),
            (ax[2], gs, es / 1e3, "$G_F$ [N/mm]", "$E_r$ [GPa]", rW[i].T, rT[i].T, rB[i].T, (b["G_F"], b["E_r"] / 1e3), "$f_t$ = %.2f MPa" % b["f_t"])):
        cf = a.contourf(X, Y, ZW, levels=np.linspace(0, 20, 21), cmap="viridis_r", extend="max")
        ct = a.contour(X, Y, ZT, levels=lev, colors="#90caf9", linewidths=1.0); a.clabel(ct, fontsize=7, fmt="%g")
        cb = a.contour(X, Y, ZB, levels=lev, colors="#ef9a9a", linewidths=1.0, linestyles="--"); a.clabel(cb, fontsize=7, fmt="%g")
        a.plot(*pt, "*", ms=14, mfc="white", mec="black", mew=1.2)
        if common:
            a.plot(common["G_F"], common["f_t"] if a is ax[1] else common["E_r"] / 1e3, "D", ms=8, mfc="#ef6c00", mec="black", mew=1.0)
        a.set_xlabel(xl); a.set_ylabel(yl); a.set_title("misfits at " + tt, fontsize=10)
    ax[1].legend([Line2D([], [], c="#90caf9"), Line2D([], [], c="#ef9a9a", ls="--"), Line2D([], [], ls="none", marker="*", ms=12, mfc="white", mec="black")]
                 + ([Line2D([], [], ls="none", marker="D", ms=7, mfc="#ef6c00", mec="black")] if common else []),
                 ["tension [%]", "bending [%]", "common" if b.get("common") else LAWS[LAW]["name"] + " alone"] + (["common"] if common else []),
                 fontsize=8, loc="upper left", framealpha=0.85)
    fig.colorbar(cf, ax=ax[1:], shrink=0.9, label="the larger of the two misfits [%]")
    plt.show()
    name = LAWS[LAW]["name"]
    sets = [(name + " alone" if not b.get("common") else "common", b)] + ([("common", common)] if common else [])
    show([{"parameter": p, **{s: f(q) for s, q in sets}} for p, f in (
             ("E [MPa]", lambda q: "%.0f" % q["E"]), ("f_c [MPa]", lambda q: "%.1f" % q["f_c"]), ("f_t [MPa]", lambda q: "%.2f" % q["f_t"]),
             ("G_F [N/mm]", lambda q: "%.2f" % q["G_F"]), ("E_r [GPa]", lambda q: "%.0f" % (q["E_r"] / 1e3)), ("f_ru [MPa]", lambda q: "%.0f" % q["f_ru"]),
             ("ε_u [%]", lambda q: "%.2f" % (100 * q["eps_u"])))],
         name + ": the material (E and f_c measured; f_ru = E_r ε_u/1.01)")
    show([{"coupon": c, **{s + ", run directly [%]": "%.1f" % (100 * q.get("verified", {}).get("rel_" + k, np.nan)) for s, q in sets},
           "that coupon alone, least [%]": "%.1f" % np.nanmin(R)} for c, k, R in (("tension", "tension", rT), ("bending", "bending", rB))],
         name + ": misfit, rms to the tests' mean over its largest force")


def timing(best=None):
    """How long each step of the study took to compute (the times stored with the results), as a row."""
    b = best or json.load(open(STUDY / "best.json"))
    use(b.get("law", "m7"))
    T = json.load(open(STUDY / "tension.json"))
    ps = [bend_path(*p) for p in itertools.product(FB, GB, EB) if bend_path(*p).exists()]
    dt = [json.load(open(p)).get("dt_s", np.nan) for p in ps]
    end = [os.path.getmtime(p) for p in ps]                # the wall time of the grid: the union of the runs' intervals
    wall, cur = 0.0, None                                  # (runs of different sessions, without the gaps between)
    for t0_, t1_ in sorted((e - d, e) for e, d in zip(end, dt)):
        if cur is None or t0_ > cur[1]:
            wall += 0.0 if cur is None else cur[1] - cur[0]; cur = [t0_, t1_]
        else:
            cur[1] = max(cur[1], t1_)
    wall += cur[1] - cur[0]
    dv = json.load(open(bend_path(b["f_t"], b["G_F"], b["E_r"]))).get("dt_s", np.nan)
    return {"law": LAWS[LAW]["name"], "tension map": hms(T.get("dt_s", np.nan)), "bending runs": len(dt), "each run": "%s to %s" % (hms(min(dt)), hms(max(dt))),
            "sum of the runs": hms(sum(dt)), "wall, 10 at a time": hms(wall), "search": hms(b.get("dt_s", np.nan)), "found material run": hms(dv)}


def timings(cal):
    """The computation times of the calibration as one table: each law's studies, then the common search and its runs."""
    rows = [timing(cal[l]) for l in LAWS]
    c = cal["common"]
    dv = [json.load(open(HERE / LAWS[l]["study"] / "bend" / ("bend_ft%g_Gf%g_Er%.0f.json" % (c["f_t"], c["G_F"], c["E_r"])))).get("dt_s", np.nan) for l in LAWS]
    rows.append({"law": "common", "tension map": "–", "bending runs": "–", "each run": "–", "sum of the runs": "–", "wall, 10 at a time": "–",
                 "search": hms(c.get("dt_s", np.nan)), "found material run": " + ".join(hms(d) for d in dv)})
    show(rows, "Computation times of the calibration")


COMMON = HERE / "material_study_common" / "best.json"     # one material for both laws (user, 29 Oct 2026: "the material
                                                          # parameters for Cem2 and M7 should be the same")


def common(recalculate=False, n=(23, 27, 46)):
    """One material for M7 and Cementitious2: both laws' misfits on both coupons on a dense grid of the box both
    bending grids span, the material where the largest of the four is least (rounded as in analyse); f_ru from the
    tension tests and the mean of both laws' bending warp strains at W_FAIL -> material_study_common/best.json."""
    if COMMON.exists() and not recalculate:
        return json.load(open(COMMON))
    t0 = time.time()
    box = [(max(LAWS[l][k][0] for l in LAWS), min(LAWS[l][k][-1] for l in LAWS)) for k in ("FB", "GB", "EB")]
    fs, gs, es = (np.linspace(lo, hi, m) for (lo, hi), m in zip(box, n))
    R = {}
    for law in LAWS:
        use(law); surf = _surfaces()
        R[law] = [np.stack(a, axis=-1) for a in zip(*(misfits(fs, gs, e, surf) for e in es))]   # rT, rB, eu
    worst = np.fmax.reduce([R[l][q] for l in LAWS for q in (0, 1)])
    i, j, k = np.unravel_index(np.nanargmin(worst), worst.shape)
    f_t, G_F, E_r = round(round(fs[i] / 0.05) * 0.05, 2), round(float(gs[j]), 2), round(es[k] / 1000) * 1000.0
    eu_T, eu_tests = _tension_eps_u()
    eu_B = {l: float(R[l][2][i, j, k]) for l in LAWS}
    eps_u = 0.5 * (eu_T + np.mean(list(eu_B.values())))
    c = dict(f_t=f_t, G_F=float(G_F), E_r=E_r, f_ru=round(E_r * eps_u / 1.01, 1), E=E_C, f_c=F_C, eps_u=eps_u, eps_u_tension=eu_T,
             eps_u_tension_tests=eu_tests, grid=dict(f_t=fs.tolist(), G_F=gs.tolist(), E_r=es.tolist()), dt_s=time.time() - t0,
             laws={l: dict(rel_T=R[l][0].tolist(), rel_B=R[l][1].tolist(), rel_tension=float(R[l][0][i, j, k]), rel_bending=float(R[l][1][i, j, k]),
                           eps_r_bending_at_fail=eu_B[l]) for l in LAWS})
    COMMON.parent.mkdir(exist_ok=True)
    json.dump(c, open(COMMON, "w"))
    return c


def verify_common(c):
    """The common material run directly with both laws (point law and bending coupon, rupture off); the misfits and the
    warp strains at W_FAIL from these runs, f_ru from them."""
    eu = {}
    for law in LAWS:
        use(law)
        bending([(c["f_t"], c["G_F"], c["E_r"])])
        g, Fm = tension_mean(c["E_r"])
        F = A_c * np.r_[0.0, sigma_c(c["f_t"], c["G_F"], g[1:])] + A_f * c["E_r"] * g
        Rb = json.load(open(bend_path(c["f_t"], c["G_F"], c["E_r"]))); w = np.r_[0.0, Rb["w_mm"]]
        gm, Fb = _bend_mean()
        eu[law] = float(np.interp(W_FAIL, w, np.r_[0.0, Rb["eps_r"]["max"]]))
        c["laws"][law]["verified"] = dict(rel_tension=float(np.sqrt(np.mean((F - Fm) ** 2)) / Fm.max()),
                                          rel_bending=float(np.sqrt(np.mean((np.interp(gm, w, np.r_[0.0, Rb["F_N"]]) - Fb) ** 2)) / Fb.max()),
                                          eps_r_bending_at_fail=eu[law])
    c["eps_u"] = 0.5 * (c["eps_u_tension"] + np.mean(list(eu.values())))
    c["f_ru"] = round(c["E_r"] * c["eps_u"] / 1.01, 1)
    json.dump(c, open(COMMON, "w"))
    return c


def view(c, law):
    """The common material seen by one law, in the form of that law's best (for plot, material, the report)."""
    q = c["laws"][law]
    return dict(law=law, common=True, f_t=c["f_t"], G_F=c["G_F"], E_r=c["E_r"], f_ru=c["f_ru"], E=c["E"], f_c=c["f_c"], eps_u=c["eps_u"],
                eps_u_tension=c["eps_u_tension"], eps_u_tension_tests=c["eps_u_tension_tests"],
                eps_r_bending_both={l: c["laws"][l].get("verified", c["laws"][l])["eps_r_bending_at_fail"] for l in c["laws"]},
                eps_r_bending_at_fail=q["eps_r_bending_at_fail"], rel_tension=q["rel_tension"], rel_bending=q["rel_bending"],
                grid=c["grid"], rel_T=q["rel_T"], rel_B=q["rel_B"], verified=q.get("verified", {}), dt_s=c["dt_s"])


def calibrate(recalculate=False):
    """The calibration: the best material of M7 alone, of Cementitious2 alone and the best common to both, each run
    directly (user, 29 Oct 2026: "everytime you do the calibration, you need to find the best value for M7, the best
    values for Cem2, and the best value for both")."""
    cal = {}
    for law in LAWS:
        tension(recalculate, law=law)
        bending(recalculate=recalculate, law=law)
        b = analyse(recalculate, law=law)
        cal[law] = verify(b) if recalculate or "verified" not in b else b
    c = common(recalculate)
    cal["common"] = verify_common(c) if recalculate or any("verified" not in q for q in c["laws"].values()) else c
    return cal


def inputs(cal):
    """The three input parameter sets as a table; the materials to run, one per law and set: (law, "own" | "common")."""
    c = cal["common"]
    rows = []
    for name, q, laws in (("M7 alone", cal["m7"], {"m7": cal["m7"].get("verified", {})}),
                          ("Cementitious2 alone", cal["c2"], {"c2": cal["c2"].get("verified", {})}),
                          ("common", c, {l: c["laws"][l].get("verified", {}) for l in c["laws"]})):
        row = {"input set": name, "E [MPa]": "%.0f" % q["E"], "f_c [MPa]": "%.1f" % q["f_c"], "f_t [MPa]": "%.2f" % q["f_t"],
               "G_F [N/mm]": "%.2f" % q["G_F"], "E_r [GPa]": "%.0f" % (q["E_r"] / 1e3), "f_ru [MPa]": "%.0f" % q["f_ru"]}
        for l, n in (("m7", "M7"), ("c2", "Cem2")):
            v = laws.get(l, {})
            row[n + " tension [%]"] = "%.1f" % (100 * v["rel_tension"]) if v else ""
            row[n + " bending [%]"] = "%.1f" % (100 * v["rel_bending"]) if v else ""
        rows.append(row)
    show(rows, "The three input parameter sets and their misfits run directly (rms to the tests' mean over its largest force)")
    return {(l, s): material(cal[l] if s == "own" else view(c, l)) for l in ("m7", "c2") for s in ("own", "common")}
