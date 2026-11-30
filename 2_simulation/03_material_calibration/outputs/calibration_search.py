"""The calibration as a search instead of the grid (user, 31 Oct 2026: "are you simulating brute force? or is there a
search for the calibration, because it should be run really fast"; 1 Nov 2026: "you can define another fctm for the
concrete, instead of 7 something, the tension and bending curve needs to match").

Inputs, measured and held: E 33 500 MPa (prisms), f_c 89.5 MPa (cylinders), nu 0.2, the coupons and their tests' mean
curves. Fitted to the tests: the tensile strength f_t, the fracture energy G_F and the rovings' modulus E_r (rupture
off); f_ru last from the tension tests' failure strain, the bending coupons having crushed with the rovings far from rupture. The flexural strength of the prisms, 7.14 MPa,
is not f_t: held as f_t (31 Oct 2026, outputs/material_search/ft7.14_held/) both coupons cracked late and most steps
lost their equilibrium. Fixed by the equivalence of both laws (docs/material_equivalence.md), not by the tests: M7's
k1, c17, h0 and Cementitious2's eps_cp, f_c0, w_d.

The criterion is that of the grid (material_study.analyse and common): the largest of the coupons' misfits least,
each misfit the rms against the tests' mean over the mean's largest force (tension to 1.22 %, bending to 42.8 mm).

The search is a trust-region step on the linearised misfits [Conn et al. 2000; Madsen 1975 for the minimax]. At
the iterate x the residual vectors r_c of the coupons (the tension point law, the 3-D bending run) and their forward
differences at x + h_k e_k give the linear model r_c(x + d) = r_c + J_c d. The step d minimises the model's largest
misfit max_c |r_c + J_c d| over the lattice of the rounding (0.01 N/mm, 1 GPa, 0.05 MPa) inside the trust region
|d_k| <= Delta h_k. The step is taken when the true largest misfit falls. The region doubles when the model predicted
the fall well (rho > 0.75) and the step reached its edge, and halves when it did not (rho < 0.25). The runs of the
next iterate and of its differences go at once, in parallel. The search ends when no lattice step lowers the model,
or when the region is smaller than the lattice.

    python outputs/calibration_search.py                      # the three sets -> outputs/material_search/
    python outputs/calibration_search.py own m7 [cores=10]    # one law alone (m7, c2)
    python outputs/calibration_search.py common               # one material for both laws
    ... free=G_F,E_r ft0=7.14                                 # f_t held at ft0 (the sets of 31 Oct 2026)
"""
import itertools, json, os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent                   # outputs/
OUT = HERE / "material_search"
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
import identify_point as ip                               # noqa: E402  the measured concrete, the tension tests
import material_study as ms                               # noqa: E402  the point law, the tests' means, the bending runs
import module_calibration as mc                           # noqa: E402  the equivalent constants
from module_study import hms                              # noqa: E402  a computation time as 0h30m20s

F_CT_FL = ip.LC3["f_ct"]                                  # flexural strength of the 40 mm prisms, measured, not f_t (user, 1 Nov 2026)
F_T0 = 3.5                                                # the start of f_t, the grid's set of 30 Oct 2026
KEYS = ("f_t", "G_F", "E_r")
FREE = ("f_t", "G_F", "E_r")                              # searched (user, 1 Nov 2026)
LATTICE = dict(f_t=0.05, G_F=0.01, E_r=1000.0)           # the rounding of the grid's materials (material_study.analyse)
H = dict(f_t=0.25, G_F=0.05, E_r=5000.0)                 # the forward-difference steps, 5 lattice steps and more
BOUNDS = dict(f_t=(1.5, 8.0), G_F=(0.05, 3.0), E_r=(90000.0, 230000.0))
NAMES = dict(m7="M7", c2="Cementitious2")


def _snap(x, free):
    """The free parameters of x on the lattice, inside the bounds; the held ones as they are."""
    return {k: float(np.clip(round(round(x[k] / LATTICE[k]) * LATTICE[k], 2), *BOUNDS[k])) if k in free else float(x[k]) for k in KEYS}


def _p(x):
    return (round(x["f_t"], 2), round(x["G_F"], 2), float(round(x["E_r"])))


def _path(law, p):
    """The run of the point p = (f_t, G_F, E_r), in the folder of the grid study (material_study.bend_path)."""
    return HERE / ms.LAWS[law]["study"] / "bend" / ("bend_ft%g_Gf%g_Er%.0f.json" % p)


def _fits(jobs, cores):
    """The equivalent constants the jobs need, in one parallel round: M7 at the coupon's knots and at the band of the
    point law, Cementitious2 the compression of the M7 at the mean knot (which also gives M7's fit at that knot)."""
    kn = ms.coupon_band()["knots"]
    args = []
    for law, (f, g, e) in jobs:
        args += [tuple(a) for a in mc.mesh_args(ms.E_C, f, ms.F_C, g, law, kn)]
        if law == "m7":
            args.append((ms.E_C, f, ms.F_C, g, ms.H_POINT, False))
    args = list(dict.fromkeys(args))
    args = [a for a in args if not (not a[5] and (a[:5] + (True,)) in args)]   # M7 at the mean knot comes with Cementitious2's
    c = json.load(open(mc.EQ_CACHE)) if mc.EQ_CACHE.exists() else {}
    todo = [a for a in args if not mc._cached(a, c)]
    if todo:
        os.environ["OMP_NUM_THREADS"] = "1"
        with Pool(min(cores, len(todo))) as pool:
            pool.map(mc._eq_one, todo, chunksize=1)
    return kn


def _reach(law, p, kn):
    """M7 reaches G_F at f_t at every knot and at the band of the point law; Cementitious2 always."""
    if law == "c2":
        return True
    f, g, _ = p
    return all(mc.m7_band(ms.E_C, f, ms.F_C, g, h) is not None for h in list(kn) + [ms.H_POINT])


def _runs(jobs, cores, log):
    """The bending runs of the jobs not cached, all at once (cores threads shared), as material_study.bending."""
    todo = [j for j in dict.fromkeys(jobs) if not _path(*j).exists()]
    if not todo:
        return 0
    nt = str(max(1, int(round(cores / min(len(todo), cores)))))
    env = dict(os.environ, OMP_NUM_THREADS=nt, OPENBLAS_NUM_THREADS=nt, MKL_NUM_THREADS=nt, MPLBACKEND="Agg")
    run, t0, n = [], time.time(), len(todo)
    while todo or run:
        while todo and len(run) < cores:
            law, (f_t, G_F, E_r) = j = todo.pop(0); out = _path(*j); out.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(HERE / "run_bending.py"), "1.0", "40", "30", "60", "iter", "10", str(out.relative_to(HERE)), "4", "implicit",
                   "mat=%sid" % law, "steps=fine", "rstrain", "Er=%r" % float(E_r), "fru=1e6", "ft=%r" % float(f_t), "Gf=%r" % float(G_F),
                   "fc=%r" % ms.F_C, "equiv"]
            run.append((j, subprocess.Popen(cmd, cwd=_paths.SOLVER, stdout=open(out.with_suffix(".log"), "w"), stderr=subprocess.STDOUT, env=env)))
        time.sleep(2)
        for j, pr in [r for r in run if r[1].poll() is not None]:
            run.remove((j, pr))
            log("    %s f_t %g G_F %g E_r %.0f: exit %d, %s" % ((NAMES[j[0]],) + j[1] + (pr.returncode, hms(time.time() - t0))))
    return n


_MEANS = {}


def _bend_mean():
    if "b" not in _MEANS:
        _MEANS["b"] = ms._bend_mean()
    return _MEANS["b"]


def _residuals(law, p):
    """The residual vectors of both coupons at p, scaled so that their norms are the misfits, and the largest warp
    strain of the bending run at W_FAIL; None when the run did not reach the tests' deflection."""
    ms.use(law)
    f_t, G_F, E_r = p
    g, Fm = ms.tension_mean(E_r)
    F = ms.A_c * np.r_[0.0, ms.sigma_c(f_t, G_F, g[1:])] + ms.A_f * E_r * g
    R = json.load(open(_path(law, p))); w = np.r_[0.0, R["w_mm"]]
    gm, Fb = _bend_mean()
    if w[-1] < ms.W_FAIL:
        return None
    rB = (np.interp(gm, w, np.r_[0.0, R["F_N"]]) - Fb) / Fb.max() / np.sqrt(len(gm))
    return dict(T=(F - Fm) / Fm.max() / np.sqrt(len(g)), B=rB, eu=float(np.interp(ms.W_FAIL, w, np.r_[0.0, R["eps_r"]["max"]])), run_s=R.get("dt_s"))


def _misfit(res):
    """The largest misfit of the coupons over the laws and the misfits themselves."""
    m = {l: dict(tension=float(np.linalg.norm(r["T"])), bending=float(np.linalg.norm(r["B"]))) for l, r in res.items()}
    return max(v for q in m.values() for v in q.values()), m


def _neighbours(x, free):
    """The forward-difference points of x, backward where the step leaves the bounds."""
    ys = []
    for k in free:
        y = dict(x); y[k] = x[k] + H[k] if x[k] + H[k] <= BOUNDS[k][1] else x[k] - H[k]
        ys.append(_snap(y, free))
    return ys


def search(laws=("m7",), free=FREE, x0=None, cores=10, delta=4.0, max_iter=15, name=None, recalculate=False):
    """One material for the laws (one law: its own set; both: the common set) by the trust-region search; the result,
    its history and its computation time -> material_search/<name>.json."""
    name = name or ("common" if len(laws) > 1 else laws[0])
    out = OUT / ("%s.json" % name)
    if out.exists() and not recalculate:
        return json.load(open(out))
    OUT.mkdir(exist_ok=True)
    logf = open(OUT / ("%s.log" % name), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    t0, n_runs, n_points = time.time(), 0, 0
    x = _snap(dict(dict(f_t=F_T0, G_F=0.6, E_r=125000.0), **(x0 or {})), free)
    log("search %s, %s free, start %s, %s" % (name, ",".join(free), {k: x[k] for k in KEYS}, time.strftime("%Y-%m-%d %H:%M")))
    cache = {}

    def evaluate(points):
        """The residuals of every law at the points, their fits and runs in parallel; None for a point out of reach."""
        nonlocal n_runs, n_points
        new = [y for y in points if _p(y) not in cache]
        if new:
            jobs = [(l, _p(y)) for y in new for l in laws]
            kn = _fits(jobs, cores)
            ok = [j for j in jobs if _reach(*j, kn)]
            n_runs += _runs(ok, cores, log)
            for y in new:
                res = {l: (_residuals(l, _p(y)) if (l, _p(y)) in ok else None) for l in laws}
                cache[_p(y)] = None if any(r is None for r in res.values()) else res
                n_points += 1
        return [cache[_p(y)] for y in points]

    res0, *nb = evaluate([x] + _neighbours(x, free))
    if res0 is None:
        raise SystemExit("the start %s is out of reach" % x)
    hist = []
    for it in range(max_iter):
        m0, mis = _misfit(res0)
        ys = _neighbours(x, free)
        nb = evaluate(ys)
        hist.append(dict(it=it, x=_p(x), m=m0, misfits=mis, delta=delta, dt_s=time.time() - t0))
        log("it %d: f_t %.2f G_F %.2f E_r %.0f, largest misfit %.2f %% (%s), Delta %.2f, %s" % (
            (it,) + _p(x) + (100 * m0, ", ".join("%s T %.2f B %.2f" % (NAMES[l], 100 * q["tension"], 100 * q["bending"]) for l, q in mis.items()), delta, hms(time.time() - t0))))
        free_ok = [k for k, r in zip(free, nb) if r is not None]
        if not free_ok:
            break
        J = {(l, c): np.stack([(r[l][c] - res0[l][c]) / ((y[k] - x[k]) / H[k]) for k, y, r in zip(free, ys, nb) if r is not None], axis=1)
             for l in laws for c in ("T", "B")}
        axes = []                                         # the lattice of steps inside the region and the bounds, in units of h
        for k in free_ok:
            n = int(np.floor(delta * H[k] / LATTICE[k] + 1e-9))
            v = x[k] + LATTICE[k] * np.arange(-n, n + 1)
            v = v[(v >= BOUNDS[k][0] - 1e-9) & (v <= BOUNDS[k][1] + 1e-9)]
            axes.append((v - x[k]) / H[k])
        D = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")], axis=1)
        model = np.max([np.linalg.norm(res0[l][c][None, :] + D @ J[l, c].T, axis=1) for l in laws for c in ("T", "B")], axis=0)
        i = int(np.argmin(model + 1e-12 * np.abs(D).sum(axis=1)))   # ties: the shortest step
        d = D[i]
        if np.allclose(d, 0.0) or model[i] >= m0:
            log("  no lattice step inside the region lowers the model: converged")
            break
        y = _snap(dict(x, **{k: x[k] + d_ * H[k] for k, d_ in zip(free_ok, d)}), free)
        ry, *_ = evaluate([y] + _neighbours(y, free))    # the next iterate and its differences at once
        if ry is None:
            delta = 0.5 * np.abs(d).max(); log("  step to %s out of reach, Delta %.2f" % (_p(y), delta))
            if delta * max(H[k] / LATTICE[k] for k in free_ok) < 1.0:
                break
            continue
        my, _ = _misfit(ry)
        rho = (m0 - my) / (m0 - model[i])
        edge = np.abs(d).max() >= delta - min(LATTICE[k] / H[k] for k in free_ok)
        log("  step to f_t %.2f G_F %.2f E_r %.0f: model %.2f %%, true %.2f %%, rho %.2f" % (_p(y) + (100 * model[i], 100 * my, rho)))
        if my < m0:
            x, res0 = y, ry
        if rho < 0.25:
            delta = 0.5 * np.abs(d).max()
        elif rho > 0.75 and edge:
            delta = min(2.0 * delta, 16.0)
        if delta * max(H[k] / LATTICE[k] for k in free_ok) < 1.0:
            log("  region smaller than the lattice: converged")
            break
    m, mis = _misfit(res0)
    eu_T, eu_tests = ms._tension_eps_u()
    eu_B = {l: res0[l]["eu"] for l in laws}
    eps_u = eu_T                                                  # the bending coupons crushed: the roving strength comes from the tension tests alone
    f_t, G_F, E_r = _p(x)
    r = dict(name=name, laws=list(laws), free=list(free), f_t=f_t, G_F=G_F, E_r=E_r, f_ru=round(E_r * eps_u / 1.01, 1), E=ms.E_C, f_c=ms.F_C,
             eps_u=eps_u, eps_u_tension=eu_T, eps_u_tension_tests=eu_tests, largest=m,
             misfit={l: dict(mis[l], eps_r_bending_at_fail=eu_B[l], run_s=res0[l]["run_s"]) for l in laws},
             history=hist, points=n_points, runs=n_runs, dt_s=time.time() - t0, start=_p(_snap(dict(dict(f_t=F_T0, G_F=0.6, E_r=125000.0), **(x0 or {})), free)))
    json.dump(r, open(out, "w"), indent=1)
    log("found %s: f_t %.2f G_F %.2f E_r %.0f f_ru %.1f, largest misfit %.2f %%, %d points, %d runs, %s" % (
        (name,) + _p(x) + (r["f_ru"], 100 * m, n_points, n_runs, hms(r["dt_s"]))))
    return r


def _start(law):
    """The start of a law's own search: the grid's set of that law."""
    f = HERE / ms.LAWS[law]["study"] / "best.json"
    b = json.load(open(f)) if f.exists() else {}
    return dict(f_t=b.get("f_t", F_T0), G_F=b.get("G_F", 0.6), E_r=b.get("E_r", 125000.0))


def calibrate(recalculate=False, cores=10):
    """The three sets: M7 alone and Cementitious2 alone at once (half the cores each), then the common set from the
    middle of the two -> material_search/{m7,c2,common}.json; returned in the form of material_study.calibrate."""
    todo = [l for l in ("m7", "c2") if recalculate or not (OUT / ("%s.json" % l)).exists()]
    ps = [subprocess.Popen([sys.executable, str(HERE / "calibration_search.py"), "own", l, "cores=%d" % (cores // len(todo)), "free=" + ",".join(FREE)]
                           + (["recalculate"] if recalculate else []), cwd=_paths.SOLVER) for l in todo]
    for p in ps:
        p.wait()
    own = {l: json.load(open(OUT / ("%s.json" % l))) for l in ("m7", "c2")}
    x0 = {k: 0.5 * (own["m7"][k] + own["c2"][k]) for k in KEYS}
    c = search(("m7", "c2"), free=FREE, x0=x0, cores=cores, recalculate=recalculate)
    cal = {l: _as_best(own[l], l) for l in ("m7", "c2")}
    cal["common"] = _as_common(c)
    cal["dt_s"] = max(own[l]["dt_s"] for l in ("m7", "c2")) + c["dt_s"]   # both own searches at once, then the common one
    return cal


def _as_best(r, law):
    """A law's own set in the form of material_study.analyse + verify (the misfits are those of the run itself)."""
    q = r["misfit"][law]
    v = dict(rel_tension=q["tension"], rel_bending=q["bending"], eps_r_bending_at_fail=q["eps_r_bending_at_fail"])
    return dict(law=law, f_t=r["f_t"], G_F=r["G_F"], E_r=r["E_r"], f_ru=r["f_ru"], E=r["E"], f_c=r["f_c"], eps_u=r["eps_u"],
                eps_u_tension=r["eps_u_tension"], eps_u_tension_tests=r["eps_u_tension_tests"], eps_r_bending_at_fail=q["eps_r_bending_at_fail"],
                rel_tension=q["tension"], rel_bending=q["bending"], verified=v, search=r)


def _as_common(r):
    """The common set in the form of material_study.common + verify_common."""
    laws = {l: dict(rel_tension=q["tension"], rel_bending=q["bending"], eps_r_bending_at_fail=q["eps_r_bending_at_fail"], rel_T=None, rel_B=None,
                    verified=dict(rel_tension=q["tension"], rel_bending=q["bending"], eps_r_bending_at_fail=q["eps_r_bending_at_fail"]))
            for l, q in r["misfit"].items()}
    return dict(f_t=r["f_t"], G_F=r["G_F"], E_r=r["E_r"], f_ru=r["f_ru"], E=r["E"], f_c=r["f_c"], eps_u=r["eps_u"], eps_u_tension=r["eps_u_tension"],
                eps_u_tension_tests=r["eps_u_tension_tests"], laws=laws, grid=None, dt_s=r["dt_s"], search=r)


def materials(cal):
    """The materials to run, MATS[law, "own" | "common"], in the form of material_study.inputs (without its table)."""
    return {(l, s): ms.material(cal[l] if s == "own" else ms.view(cal["common"], l)) for l in ("m7", "c2") for s in ("own", "common")}


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = dict(recalculate="recalculate" in a)
    for s in a:
        if s.startswith("cores="):
            kw["cores"] = int(s.split("=")[1])
    free = next((tuple(s.split("=")[1].split(",")) for s in a if s.startswith("free=")), FREE)
    x0 = {k: float(s.split("=")[1]) for s in a for k, p in (("f_t", "ft0="), ("G_F", "Gf0="), ("E_r", "Er0=")) if s.startswith(p)}
    tag = next((s.split("=")[1] for s in a if s.startswith("name=")), None)
    if a and a[0] == "own":
        search((a[1],), free=free, x0=dict(_start(a[1]), **x0), name=tag, **kw)
    elif a and a[0] == "common":
        search(("m7", "c2"), free=free, x0=x0 or None, name=tag, **kw)
    else:
        cal = calibrate(**kw)
        for n, q in (("M7 alone", cal["m7"]), ("Cementitious2 alone", cal["c2"]), ("common", cal["common"])):
            print("%-20s f_t %.2f G_F %.2f E_r %.0f f_ru %.1f  %s" % (n, q["f_t"], q["G_F"], q["E_r"], q["f_ru"], hms(q["search"]["dt_s"])))
