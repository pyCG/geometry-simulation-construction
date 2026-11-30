"""A finished calibration of the app on the LC3 coupons, for the notebook cg_solver_fe (user, 2 Nov 2026: "redo the notebook clean it, and just the
calibration", "just run the coupons dont run the modules", "add a table with the variables and its values from the calibration", "show me the html in
the notebook with the mesh and boundary conditions"). Only the coupons run here.

materials(job): the found sets of the job (calibration/WB2.0-LC3/job_calibration/<job>), MAT[law, "own" | "common"].
run(job, recalculate=False): both coupons of the common sets on the formulations, the rupture on, the stress of the Gauss points kept for fesolver.coupon_html.
variables(): every variable of the calibration and its value. compare(): both coupons against the tests.
page(law, s, form): the page of a set on an element formulation for a notebook cell, both coupons: the mesh, the boundary conditions, the stress, the cracks and the rovings.
run_forms(): both coupons of a set on the formulations of FORMS. forms(law): them against the tests. hourglass(): the zero-energy modes of the rules when a point cracks.
meshes(): one material on the meshes and piece lengths, with the times.
tension_variables(), tension_fit(): the calibration on the tension coupons alone (outputs/tension_calibration.py). validation(): the bending coupons with its parameters, nothing fitted on them.
section_share(): the concrete in tension and the rovings at midspan. blind_page(law): the page of both coupons of a set."""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent                   # outputs/
STUDY = HERE / "coupon_calibration"
MESH_TEST = HERE / "coarse_mesh_test"                    # the test of the meshes and piece lengths of 2 Nov 2026
STUDY.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
JOBS = _paths.PROJECT / "job_calibration"            # the jobs of the app in the coupon project (laboratory data, WB_LAB_DATA)
import coupon_study as cs, module_calibration as mc       # noqa: E402
from module_study import COLS, NAME, hms, show            # noqa: E402

JOB = "job_001"
SETS = (("m7", "own", "M7 alone"), ("c2", "own", "Cementitious2 alone"), ("m7", "common", "common, M7"), ("c2", "common", "common, Cementitious2"))
TEST_FAIL = (42.8, 48.9, 58.8)


def result(job=JOB):
    return json.load(open(JOBS / job / "result.json"))


def spec(job=JOB):
    return json.load(open(JOBS / job / "job.json"))


def _set(R, law, s):
    key = law if s == "own" else "common"
    return next(q for q in R["sets"] if q["key"] == key)


def materials(job=JOB):
    """The sets of the job as materials of coupon_study."""
    R, S = result(job), spec(job); out = {}
    for law, s, name in SETS:
        q = _set(R, law, s)
        out[law, s] = dict(law=law, set=s, name=name, E=float(S["concrete"]["E"]), f_c=float(S["concrete"]["f_c"]), f_t=q["f_t"], G_F=q["G_F"], E_r=q["E_r"], f_ru=q["f_ru"], equiv=True)
    return out


def _geo(job=JOB):
    """The coupon of the job for run_bending.py flag geo=, as the engine builds it."""
    from fesolver.calib import engine, project as pj
    P = pj.load(JOBS.parent); pj._merge(P["calibration"], spec(job)["calibration"])
    f = STUDY / ("geo_%s.json" % job); f.write_text(json.dumps(engine.geometry(P))); return f, P


def path(mat, job=JOB, form="tet4", kind="bending"):
    tail = "" if (form, kind) == ("tet4", "bending") else "_%s_%s" % (form, kind)
    return STUDY / ("%s_%s_ft%g_Gf%g_Er%.0f_fru%g%s.json" % (job, mat["law"], mat["f_t"], mat["G_F"], mat["E_r"], mat["f_ru"], tail))


#: the element formulations of the coupons (user, 3 Nov 2026): the TET10 with its rules, the wedge of fesolver/shell.py with Simpson's rule of 3 to 9 points through the depth,
#: ATENA's own equal layers and the 18-node form without the thickness locking of the 12-node one
FORMS = {"tet4": ("TET10, 4 points", "4", []), "tet14": ("TET10, 14 points", "14", []),
         "w12s3": ("wedge 12, 3 x 3 Simpson", "4", ["shell=3x3s"]), "w12s5": ("wedge 12, 3 x 5 Simpson", "4", ["shell=3x5s"]),
         "w12s7": ("wedge 12, 3 x 7 Simpson", "4", ["shell=3x7s"]), "w12s9": ("wedge 12, 3 x 9 Simpson", "4", ["shell=3x9s"]),
         "w12l9": ("wedge 12, 3 x 9 layers", "4", ["shell=3x9l"]), "w18s9": ("wedge 18, 3 x 9 Simpson", "4", ["shell=3x9s", "levels=3"])}
W_MAX = {"bending": "60", "tension": "5"}                 # the deflection, the elongation over the gauge length [mm]


def command(m, form, kind, geo, piece, out):
    """The run of a set on an element formulation and a coupon."""
    _, ngp, extra = FORMS[form]
    return ([sys.executable, str(HERE / "run_bending.py"), "1.0", "40", "30", W_MAX[kind], "iter", "%g" % piece, str(out), ngp, "implicit", "mat=%sid" % m["law"], "rstrain", "snap", "stress"]
            + (["steps=fine"] if kind == "bending" else ["steps=tension", "tension"]) + ["Er=%r" % m["E_r"], "fru=%r" % m["f_ru"], "ft=%r" % m["f_t"], "Gf=%r" % m["G_F"], "fc=%r" % m["f_c"], "E=%r" % m["E"], "geo=%s" % geo, "equiv"] + extra
            + (["form=compliance"] if m["law"] == "c2" else []))        # ATENA's secant: with the default "sqrt" the lateral stresses grow past f_t as a crack opens, under a strain along the crack normal alone


def run_forms(job=JOB, forms=tuple(FORMS), kinds=("bending", "tension"), laws=("m7", "c2"), s="common", recalculate=False, procs=5):
    """Both coupons of a set on the formulations: the fits of M7 at the bands of the meshes first, then the runs; what is on the disk stays unless recalculate."""
    geo, P = _geo(job); piece = float(P["calibration"]["fe"].get("piece", 10.0)); M = materials(job); fits = []
    todo = [(law, f, k) for law in laws for f in forms for k in kinds if recalculate or not path(M[law, s], job, f, k).exists()]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    for law, f, k in todo:
        m = M[law, s]; cmd = command(m, f, k, geo, piece, STUDY / "band.json")[:10] + ["geo=%s" % geo, "bandonly"] + (["tension"] if k == "tension" else []) + FORMS[f][2]
        kn = json.loads(subprocess.run(cmd, cwd=_paths.SOLVER, capture_output=True, text=True, env=env).stdout.strip().splitlines()[-1])["knots"]
        fits += mc.mesh_args(m["E"], m["f_t"], m["f_c"], m["G_F"], law, kn)
    if fits:
        mc.prepare(fits)
    t0 = time.time(); live = []
    while todo or live:
        while todo and len(live) < procs:
            law, f, k = todo.pop(0); out = path(M[law, s], job, f, k)
            live.append(((law, f, k), subprocess.Popen(command(M[law, s], f, k, geo, piece, out), cwd=_paths.SOLVER, env=env, stdout=open(out.with_suffix(".log"), "w"), stderr=subprocess.STDOUT)))
        time.sleep(0.5)
        for r in [r for r in live if r[1].poll() is not None]:
            live.remove(r); print(r[0], "exit", r[1].returncode, hms(time.time() - t0), flush=True)


def run(job=JOB, recalculate=False, procs=5):
    """Both coupons of the common sets on the formulations, what is on the disk stays unless recalculate."""
    t0 = time.time(); run_forms(job, recalculate=recalculate, procs=procs)
    print("the coupons of %s in %s" % (job, hms(time.time() - t0)))


def _first_rupture(B):
    w, br = np.asarray(B["w_mm"]), np.asarray(B["broken"])
    return float(w[np.argmax(br > 0)]) if (br > 0).any() else None


def variables(job=JOB):
    """Every variable of the calibration and its value, one column per input set."""
    from fesolver.calib import project as pj
    R, S = result(job), spec(job); F = S["calibration"]["fe"]; geo, P = _geo(job); C = S["concrete"]
    B_ = P["specimens"]["bending"]; T_ = P["specimens"]["tension"]
    out = subprocess.run([sys.executable, str(HERE / "run_bending.py"), "1.0", "40", "30", "60", "iter", "10", "band.json", "4", "geo=%s" % geo, "bandonly"], cwd=_paths.SOLVER, capture_output=True, text=True).stdout
    bd = json.loads(out.strip().splitlines()[-1]); hb = bd["band"]
    cols = (("m7", "M7 alone"), ("c2", "Cementitious2 alone"), ("common", "common"))
    A = {k: next(q for q in R["sets"] if q["key"] == k) for k, _ in cols}; laws = dict(m7=("m7",), c2=("c2",), common=("m7", "c2"))
    B = {(l, s): json.load(open(path(materials(job)[l, s], job))) for l, s, _ in SETS}
    E, f_c = float(C["E"]), float(C["f_c"]); rows = []

    def row(how, sym, var, unit, f):
        rows.append(dict({"": how, "symbol": sym, "variable": var, "unit": unit}, **{n: f(k) if callable(f) else f for k, n in cols}))
    for sym, var, unit, v in (("E", "Young's modulus of the concrete", "MPa", "%.0f" % E), ("f_c", "compressive strength of the concrete", "MPa", "%.1f" % f_c), ("ν", "Poisson's ratio of the concrete", "–", "%.1f" % float(C["nu"])),
                              ("L", "span of the bending coupon", "mm", "%g" % B_["span"]), ("b, h_c", "width and depth of the coupons", "mm", "%g, %g" % (B_["b"], B_["h"])),
                              ("n_r, l_r", "warp rovings and their spacing", "–, mm", "%d, %g" % (B_["n_r"], B_["spacing"])), ("A_r, A_w", "area of a warp and of a weft roving", "mm²", "%g, %g" % (B_["A_r"], B_["A_weft"])),
                              ("s", "band of the point law of the tension coupon", "mm", "%.1f" % T_["crack_spacing"])):
        row("held", sym, var, unit, v)
    Bm = B["c2", "common"]
    for sym, var, unit, v in (("l_e", "element size", "mm", "%g" % F["mesh"]), ("", "TET10 elements, nodes", "–", "%d, %d" % (Bm["n_tets"], len(Bm["nodes"]))), ("h_e", "band of the elements: smallest, mean, largest", "mm", ", ".join("%.1f" % x for x in bd["knots"])),
                              ("", "length of a roving piece, pieces", "mm, –", "%g, %d" % (F.get("piece", 10.0), Bm["n_bars"]))):
        row("mesh", sym, var, unit, v)
    row("fitted", "f_t", "axial tensile strength of the concrete", "MPa", lambda k: "%.2f" % A[k]["f_t"])
    row("fitted", "G_F", "fracture energy of the concrete", "N/mm", lambda k: "%.2f" % A[k]["G_F"])
    row("fitted", "E_r", "modulus of the rovings", "GPa", lambda k: "%.0f" % (A[k]["E_r"] / 1e3))
    row("tension tests", "ε_u", "failure strain of the rovings, mean of the tests", "%", lambda k: "%.3f" % (100 * A[k]["eps_u"]))
    row("tension tests", "f_ru", "strength of the rovings, E_r ε_u/1.01", "MPa", lambda k: "%.0f" % A[k]["f_ru"])
    row("follows", "w_c", "crack opening at zero stress, 5.14 G_F/f_t", "mm", lambda k: "%.3f" % (5.14 * A[k]["G_F"] / A[k]["f_t"]))

    def m7(k, key):
        if "m7" not in laws[k]:
            return ""
        c = mc.m7_band(E, A[k]["f_t"], f_c, A[k]["G_F"], hb)
        return key(c) if c else "out of reach"

    def c2(k, key):
        if "c2" not in laws[k]:
            return ""
        c = mc.equivalent(E, A[k]["f_t"], f_c, A[k]["G_F"], hb)["c2"]
        return key(c) if c else "out of reach"
    for sym, var, unit, key in (("k_1", "M7 at the mean band", "10⁻⁴", lambda c: "%.3f" % (1e4 * c["k1"])), ("c_17", "M7 at the mean band", "–", lambda c: "%.3f" % c["c17"]), ("h_0", "M7 at the mean band", "mm", lambda c: "%.1f" % c["h0"])):
        row("follows", sym, var, unit, lambda k, key=key: m7(k, key))
    for sym, var, unit, key in (("ε_c1", "Cementitious2, peak strain in compression, that of M7", "‰", lambda c: "%.2f" % (1e3 * c["eps_c1"])), ("ε_cp", "Cementitious2, plastic strain at f_c", "‰", lambda c: "%.2f" % (1e3 * c["ecp"])),
                                ("f_c0", "Cementitious2, onset of the nonlinearity", "MPa", lambda c: "%.1f" % c["fc0"]), ("w_d", "Cementitious2, crushing displacement", "mm", lambda c: "%.2f" % c["wd"])):
        row("follows", sym, var, unit, lambda k, key=key: c2(k, key))
    fm = lambda v: "" if v is None else "%.1f" % (100 * v)   # noqa: E731
    for l in ("m7", "c2"):
        for c_, n_ in (("tension", "tension coupon"), ("bending", "bending coupon")):
            row("result", "ρ", "misfit of %s, %s" % (NAME[l], n_), "%", lambda k, l=l, c_=c_: fm(A[k]["misfit"].get(l, {}).get(c_)))
    sk = lambda k: "own" if k != "common" else "common"   # noqa: E731
    for l in ("m7", "c2"):
        row("result", "w_r", "first roving rupture, %s; the tests fail at 42.8, 48.9, 58.8" % NAME[l], "mm",
            lambda k, l=l: (("%.0f" % r if (r := _first_rupture(B[l, sk(k)])) is not None else "none by 60") if l in laws[k] else ""))
    row("result", "", "points of the search, computed in", "–", lambda k: "%d, %s" % (A[k]["points"], hms(A[k]["search_s"])))
    show(rows, "The variables of the calibration and their values")


def page(law="c2", s="common", job=JOB, form="w12s9", height=1190):
    """The page of a set on an element formulation for a notebook cell, the bending and the tension coupon behind tabs: display(page("c2"))."""
    from fesolver import coupon_html as ch
    b, t = (path(materials(job)[law, s], job, form, k) for k in ("bending", "tension"))
    return ch.pair(b, t, height)


def forms(law="m7", s="common", job=JOB, which=tuple(FORMS)):
    """The formulations of FORMS on both coupons with one set of parameters against the tests: the set was found on the TET10 of 4 points, nothing is fitted again here."""
    m = materials(job)[law, s]; fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained")
    qid = json.load(open(cs.ID))["m7"]; gm, Fm = cs._mean_bending(); g_, F_ = cs.ip.mean_curve(list(cs.REF["tension"].values()), "eps", "F_N", E_c=qid["E"], E_r=float(m["E_r"]))[:2]
    a.plot(1e3 * g_, F_ / 1e3, c="black", lw=2.4, label="tests, mean"); b.plot(gm, Fm, c="black", lw=2.4, label="tests, mean")
    style = {"tet4": ("#7a7a7a", "-"), "tet14": ("#7a7a7a", "--"), "w12s3": ("#9ecae1", "-"), "w12s5": ("#4292c6", "-"), "w12s7": ("#08519c", "-"), "w12s9": ("#b2182b", "-"), "w12l9": ("#b2182b", ":"), "w18s9": ("#67001f", "--")}
    rows = []
    for f in which:
        q, row = {}, {"": FORMS[f][0]}
        for k, ax, x_ in (("tension", a, 1e3 / 300.0), ("bending", b, 1.0)):
            r = path(m, job, f, k)
            if not r.exists():
                row[k] = "no run"; continue
            B = json.load(open(r)); w, F = np.asarray(B["w_mm"]), np.asarray(B["F_N"]); q[k] = (w, F); nc = np.asarray(B["relres"]) > 0.0501
            ax.plot(np.r_[0, x_ * w], np.r_[0, (F / 1e3 if k == "tension" else F)], lw=1.8, c=style[f][0], ls=style[f][1], label=FORMS[f][0])
            good = F[~nc] if (~nc).any() else F
            row["largest F, %s [N]" % k] = "%.0f" % good.max(); row["steps above 5 %%, %s" % k] = "%d of %d" % (nc.sum(), len(w)); row["computed, %s" % k] = hms(B.get("dt_s", np.nan))
        if "bending" in q:
            row["rms to the mean, bending [%]"] = "%.1f" % (100 * np.sqrt(np.mean((np.interp(gm, np.r_[0, q["bending"][0]], np.r_[0, q["bending"][1]]) - Fm) ** 2)) / Fm.max())
        if "tension" in q:
            row["rms to the mean, tension [%]"] = "%.1f" % (100 * np.sqrt(np.mean((np.interp(g_, np.r_[0, q["tension"][0] / 300.0], np.r_[0, q["tension"][1]]) - F_) ** 2)) / F_.max())
        rows.append(row)
    a.set_xlabel(r"mean strain of the 300 mm gauge  [$\times10^{-3}$]"); a.set_ylabel("force $F$ [kN]"); a.set_xlim(0, 17); a.set_ylim(bottom=0); a.set_title("Tension coupon (3-D FE)", fontsize=10); a.legend(fontsize=8, loc="upper left")
    b.set_xlabel("deflection of the loaded line [mm]"); b.set_ylabel("force $F$ [N]"); b.set_xlim(0, 62); b.set_ylim(bottom=0); b.set_title("Bending coupon (3-D FE), %s, %s set" % (NAME.get(law, law), s), fontsize=10); b.legend(fontsize=8, loc="upper left", ncol=2)
    plt.show()
    show(rows, "The formulations with the parameters found on the TET10 of 4 points")


def hourglass():
    """The zero-energy modes of one element beyond the six of the rigid body, elastic and with one integration point cracked (normal x open, its shear reduced)."""
    from fesolver import elements as el, nonlinear as nl, shell
    D = el.D_iso(33500.0, 0.2); Dc = D.copy()
    for k, f in ((0, 1e-6), (3, 1e-3), (5, 1e-3)):
        Dc[k, :] *= f; Dc[:, k] *= f
    C = np.array([[0, 0, 0], [30, 0, 0], [15, 26, 0], [15, 8.66, 15]], float); Xt = np.vstack([C] + [0.5 * (C[a] + C[b]) for a, b in el.MID]); Et = np.arange(10)[None]
    m12, m18 = shell.plate([0.0, 30.0], [0.0, 25.0], 15.0, 2), shell.plate([0.0, 30.0], [0.0, 25.0], 15.0, 3)
    rows = []
    for name, X, E, rule in (("TET10, 1 point (reduced)", Xt, Et, 1), ("TET10, 4 points", Xt, Et, 4), ("TET10, 14 points", Xt, Et, 14), ("wedge 12, 3 x 2 Gauss", m12.nodes, m12.tets[:1], "3x2g"), ("wedge 12, 3 x 3 Simpson", m12.nodes, m12.tets[:1], "3x3s"),
                             ("wedge 12, 3 x 5 Simpson", m12.nodes, m12.tets[:1], "3x5s"), ("wedge 12, 3 x 9 Simpson", m12.nodes, m12.tets[:1], "3x9s"), ("wedge 18, 3 x 9 Simpson", m18.nodes, m18.tets[:1], "3x9s")):
        B, V, W = nl._gp_B(X, E, rule); w = [float(np.ravel(V * q)[0]) for q in W]
        K = lambda Ds: sum(a * b[0].T @ d @ b[0] for a, b, d in zip(w, B, Ds))   # noqa: E731
        e0, e1 = np.linalg.eigvalsh(K([D] * len(B))), np.linalg.eigvalsh(K([Dc] + [D] * (len(B) - 1)))
        z0, z1 = int((np.abs(e0) < 1e-9 * e0.max()).sum()) - 6, int((np.abs(e1) < 1e-9 * e1.max()).sum()) - 6
        rows.append({"": name, "points": len(B), "extra zero modes, elastic": z0, "extra zero modes, one point cracked": z1, "softest mode, cracked over elastic": "%.3f" % (np.sort(np.abs(e1))[6] / np.sort(np.abs(e0))[6]) if z0 == 0 else "-"})
    show(rows, "Zero-energy modes of one element")


def model(params=None, seeds=(0,), laws=("m7", "c2"), element="w12s9e", save=None):
    """The corrected model on both coupons against the tests, the converged steps: the jobs of fesolver.coupon_jobs for every law (and seed, with a strength field), started when they are not on the disk."""
    from fesolver import coupon_jobs as cj
    from fesolver.coupon_html import CONVERGED
    jobs = {(l, sd): cj.submit(dict(params or {}, law=l, element=element, seed=sd)) for l in laws for sd in seeds}
    state = {i: json.load(open(cj.JOBS / i / "status.json")) for i in jobs.values()}
    wait = [k for k, i in jobs.items() if state[i].get("state") != "done"]
    if wait:
        print("%d of %d jobs still running, this cell again when they are done" % (len(wait), len(jobs)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained")
    qid = json.load(open(cs.ID))["m7"]; gm, Fm = cs._mean_bending(); P = dict(cj.DEFAULTS, **(params or {}))
    g_, F_ = cs.ip.mean_curve(list(cs.REF["tension"].values()), "eps", "F_N", E_c=qid["E"], E_r=float(P["E_r"]))[:2]
    for (name, T), gr in zip(cs.REF["tension"].items(), cs.GREYS):
        a.plot(1e3 * np.maximum.accumulate(np.asarray(T["eps"], float)), np.asarray(T["F_N"], float) / 1e3, c=gr, lw=1.0, label="test " + name)
    a.plot(1e3 * g_, F_ / 1e3, c="black", lw=2.4, label="tests, mean")
    for (name, T), gr in zip(cs.REF["bending"].items(), cs.GREYS):
        b.plot(T["w_mm"], T["F_N"], c=gr, lw=1.0, label="test " + name)
    b.plot(gm, Fm, c="black", lw=2.4, label="tests, mean")
    rows = []
    for l in laws:
        for sd in seeds:
            i = jobs[l, sd]
            if state[i].get("state") != "done":
                continue
            row = {"": "%s, seed %d" % (NAME[l], sd)}
            for k, ax, x_, y_ in (("tension", a, 1e3 / float(cj.GEO["gauge"]), 1e-3), ("bending", b, 1.0, 1.0)):
                R = json.load(open(cj.JOBS / i / (k + ".json"))); ok = np.asarray(R["relres"], float) <= CONVERGED; w, F = np.asarray(R["w_mm"])[ok], np.asarray(R["F_N"])[ok]
                ax.plot(np.r_[0, x_ * w], np.r_[0, y_ * F], lw=1.3, c=COLS[l], alpha=0.85, label="%s, seed %d" % (NAME[l], sd))
                row["F max, %s" % k] = "%.0f N at %.2f %s" % (F.max(), (x_ * w)[F.argmax()], "mm" if k == "bending" else "per mille"); row["computed, %s" % k] = hms(R.get("dt_s", np.nan))
                if k == "bending":
                    row.update({"F at %d mm" % x: "%.0f" % np.interp(x, w, F) for x in (2, 10, 20, 40)})
                    row["rms to the mean [%]"] = "%.1f" % (100 * np.sqrt(np.mean((np.interp(gm[gm <= w[-1]], np.r_[0, w], np.r_[0, F]) - Fm[gm <= w[-1]]) ** 2)) / Fm.max())
            rows.append(row)
    a.set_xlabel(r"mean strain of the 300 mm gauge  [$\times10^{-3}$]"); a.set_ylabel("force $F$ [kN]"); a.set_xlim(0, 19); a.set_ylim(bottom=0); a.set_title("Tension coupon", fontsize=10); a.legend(fontsize=7, loc="upper left", ncol=2)
    b.set_xlabel("deflection of the loaded line [mm]"); b.set_ylabel("force $F$ [N]"); b.set_xlim(0, 62); b.set_ylim(bottom=0); b.set_title("Bending coupon", fontsize=10); b.legend(fontsize=7, loc="upper left", ncol=2)
    if save:
        fig.savefig(save)
    plt.show()
    show(rows, "The corrected model, f_t %g MPa with the Weibull modulus %g in strips of %g mm, G_F %g N/mm" % (P["f_t"], P["m"], P["l_f"], P["G_F"]))



#: The sets found on the tension coupons alone: the set, its label, the law it runs and the line
TENSION_SETS = (("m7", "M7 alone", "m7", "-"), ("c2", "Cementitious2 alone", "c2", "-"), ("common", "common, M7", "m7", "--"), ("common", "common, Cementitious2", "c2", "--"))
WEDGE = "w12s9e"


def tension_only(recalculate=False):
    """The three sets of outputs/tension_calibration.py and the jobs that run both coupons with them, (set, law) -> id, started when they are not on the disk."""
    import tension_calibration as tc
    from fesolver import coupon_jobs as cj
    R = tc.calibrate(recalculate=recalculate, log=lambda m: None)
    return R, {(s, l): cj.submit(dict(law=l, element=WEDGE, f_t=R[s]["f_t"], G_F=R[s]["G_F"], E_r=R[s]["E_r"], f_ru=R[s]["f_ru"], s_T=0.0)) for s, _, l, _ in TENSION_SETS}


def _done(i):
    from fesolver import coupon_jobs as cj
    return json.load(open(cj.JOBS / i / "status.json")).get("state") == "done"


def _steps(i, kind):
    """The converged steps of a coupon of a job: w, F, the broken pieces and the run."""
    from fesolver import coupon_jobs as cj
    from fesolver.coupon_html import CONVERGED
    R = json.load(open(cj.JOBS / i / (kind + ".json"))); ok = np.asarray(R["relres"], float) <= CONVERGED
    return np.asarray(R["w_mm"])[ok], np.asarray(R["F_N"])[ok], np.asarray(R["broken"])[ok], R


def tension_variables(recalculate=False):
    """The calibration on the tension coupons: what is held, what is fitted and what follows, one column per input set."""
    import tension_calibration as tc
    R, jobs = tension_only(recalculate); t = tc.Tests(); cols = (("m7", "M7 alone"), ("c2", "Cementitious2 alone"), ("common", "common")); rows = []

    def row(how, sym, var, unit, f):
        rows.append(dict({"": how, "symbol": sym, "variable": var, "unit": unit}, **{n: f(k) if callable(f) else f for k, n in cols}))
    row("held", "E", "Young's modulus of the concrete", "MPa", "%.0f" % t.E)
    row("held", "f_c", "compressive strength of the concrete", "MPa", "%.1f" % t.f_c)
    row("held", "A_c = b h", "section of the coupon, 100 x 15 mm", "mm²", "%.0f" % t.A_c)
    row("held", "A_f = n_r A_r", "section of the warp rovings, 7 x 1.85 mm²", "mm²", "%.2f" % t.A_f)
    row("mesh", "l_b = (2 A)^(1/2)", "band of the wedges", "mm", "%.1f" % tc.BAND)
    row("fitted", "f_t", "tensile strength of the concrete", "MPa", lambda k: "%.2f" % R[k]["f_t"])
    row("fitted", "G_F", "fracture energy of the law", "N/mm", lambda k: "%.2f" % R[k]["G_F"])
    row("fitted", "E_r", "modulus of the rovings", "GPa", lambda k: "%.0f" % (R[k]["E_r"] / 1e3))
    row("tension tests", "ε_u", "failure strain, mean of the four tests", "%", lambda k: "%.3f" % (100 * R[k]["eps_u"]))
    row("follows", "f_ru = E_r ε_u / 1.01", "strength of the rovings", "MPa", lambda k: "%.0f" % R[k]["f_ru"])
    row("follows", "w_c = 5.14 G_F / f_t", "crack opening at zero stress", "mm", lambda k: "%.2f" % (5.14 * R[k]["G_F"] / R[k]["f_t"]))
    row("follows", "G_F ≥ 1.354 A_c f_t² l_b / (A_f E_r)", "no fall after the cracking, Cementitious2", "N/mm", lambda k: "%.2f" % (1.354 * t.A_c * R[k]["f_t"] ** 2 * tc.BAND / (t.A_f * R[k]["E_r"])) if k != "m7" else "")
    for l in ("m7", "c2"):
        row("result", "ρ", "misfit to the mean of the tests, %s" % NAME[l], "%", lambda k, l=l: "%.1f" % (100 * R[k]["misfit"][l + ":T"]) if l + ":T" in R[k]["misfit"] else "")
    row("result", "", "points of the search, computed in", "–", lambda k: "%d, %s" % (R[k]["points"], hms(R[k]["seconds"])))
    show(rows, "The calibration on the tension coupons alone")


def _grey(ax, kind):
    for (name, T), gr in zip(cs.REF[kind].items(), cs.GREYS):
        x = 1e3 * np.maximum.accumulate(np.asarray(T["eps"], float)) if kind == "tension" else np.maximum.accumulate(np.asarray(T["w_mm"], float))
        ax.plot(x, np.asarray(T["F_N"], float) / (1e3 if kind == "tension" else 1.0), c=gr, lw=1.0, label="test " + name)


def tension_fit(recalculate=False):
    """The tension coupons, the fitted curves on the FE wedge against the tests."""
    R, jobs = tension_only(recalculate)
    g_, F_ = cs.ip.mean_curve(list(cs.REF["tension"].values()), "eps", "F_N", E_c=33500.0, E_r=R["common"]["E_r"])[:2]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.0), layout="constrained"); rows = []
    for ax in (a, b):
        _grey(ax, "tension"); ax.plot(1e3 * g_, F_ / 1e3, c="black", lw=2.4, label="tests, mean")
    for s, name, l, ls in TENSION_SETS:
        i = jobs[s, l]
        if not _done(i):
            print("%s still running" % name); continue
        w, F, br, Rn = _steps(i, "tension"); e = 1e3 * w / 300.0; n = int(np.argmax(F)) + 1
        for ax in (a, b):
            ax.plot(np.r_[0, e[:n]], np.r_[0, F[:n] / 1e3], c=COLS[l], ls=ls, lw=1.6, label=name)
        rows.append({"": name, **{"F at %g ‰ [kN]" % x: "%.1f" % (np.interp(x, e, F) / 1e3) for x in (1, 2, 5, 10)}, "largest F [kN]": "%.1f at %.1f ‰" % (F.max() / 1e3, e[n - 1]), "fall before the rupture [N]": "%.0f" % np.max(np.maximum.accumulate(F[:n]) - F[:n]), "computed in": hms(Rn.get("dt_s", np.nan))})
    rows.append({"": "tests, mean", **{"F at %g ‰ [kN]" % x: "%.1f" % (np.interp(x / 1e3, g_, F_) / 1e3) for x in (1, 2, 5, 10)}, "largest F [kN]": "21.1 to 26.1 at %s ‰" % ", ".join("%.1f" % (1e3 * v) for v in R["common"]["eps_u_tests"]), "fall before the rupture [N]": "", "computed in": ""})
    a.set_xlim(0, 19); a.set_ylim(bottom=0); a.set_title("Tension coupons, calibration", fontsize=10); a.legend(fontsize=8, loc="upper left", ncol=2)
    b.set_xlim(0, 5); b.set_ylim(0, 13); b.set_title("The first 5 ‰", fontsize=10)
    for ax in (a, b):
        ax.set_xlabel(r"mean strain of the 300 mm gauge  [$\times10^{-3}$]"); ax.set_ylabel("force $F$ [kN]")
    plt.show(); show(rows, "The tension coupons on the FE wedge, rupture on")


def validation(recalculate=False):
    """The bending coupons with the parameters of the tension coupons, nothing fitted on them: the converged steps against the tests."""
    R, jobs = tension_only(recalculate); gm, Fm = cs._mean_bending(); gm = np.asarray(gm); Fm = np.asarray(Fm)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.0), layout="constrained"); rows = []; at = (2, 4, 6, 8, 10, 20, 30, 34, 38, 42)
    for ax in (a, b):
        _grey(ax, "bending"); ax.plot(gm, Fm, c="black", lw=2.4, label="tests, mean")
    for s, name, l, ls in TENSION_SETS:
        i = jobs[s, l]
        if not _done(i):
            print("%s still running" % name); continue
        w, F, br, Rn = _steps(i, "bending"); k = br == 0; w0, F0 = w[k], F[k]
        for ax in (a, b):
            ax.plot(np.r_[0, w0], np.r_[0, F0], c=COLS[l], ls=ls, lw=1.6, marker="o", ms=3, label=name)
        cell = lambda x: "%.0f" % F0[np.abs(w0 - x) < 1e-6][0] if np.any(np.abs(w0 - x) < 1e-6) else "–"   # noqa: E731
        ov = w0 <= gm[-1]; d = np.interp(w0[ov], gm, Fm)
        rows.append({"": name, **{"F at %d mm [N]" % x: cell(x) for x in at}, "rms to the mean [% of its largest F]": "%.1f" % (100 * np.sqrt(np.mean((F0[ov] - d) ** 2)) / Fm.max()), "largest F [N]": "%.0f at %.0f mm" % (F0.max(), w0[F0.argmax()]), "converged steps": "%d of %d" % (len(w), len(Rn["w_mm"])), "computed in": hms(Rn.get("dt_s", np.nan))})
    rows.append({"": "tests, mean", **{"F at %d mm [N]" % x: "%.0f" % np.interp(x, gm, Fm) for x in at}, "rms to the mean [% of its largest F]": "", "largest F [N]": "they crush at 748 to 864 N, %s mm" % ", ".join("%.1f" % v for v in TEST_FAIL), "converged steps": "", "computed in": ""})
    a.set_xlim(0, 62); a.set_ylim(bottom=0); a.set_title("Bending coupons, validation: the line joins the converged steps", fontsize=10); a.legend(fontsize=8, loc="upper left", ncol=2)
    b.set_xlim(0, 6); b.set_ylim(0, 450); b.set_title("The first cracks", fontsize=10)
    for ax in (a, b):
        ax.set_xlabel("deflection of the loaded line [mm]"); ax.set_ylabel("force $F$ [N]")
    plt.show(); show(rows, "The bending coupons with the parameters of the tension coupons, – no converged step")


def _section_row(i):
    """The share of the force of the concrete in tension and of the rovings over the elements at midspan, about the resultant of the compression, per converged step before the rupture."""
    from fesolver import coupon_jobs as cj, nonlinear as nl, shell
    from fesolver.coupon_html import CONVERGED
    d = cj.JOBS / i; R = json.load(open(d / "bending.json")); Z = np.load(d / "bending_snapshots.npz"); X, T = Z["nodes"], Z["tets"]; rule = str(Z["rule"])
    _, V, W = nl._gp_B(X, T, rule); dv = np.array([np.asarray(V) * q for q in W]).T; a = min(q for q in np.abs(X[T[:, :3], 0]).ravel() if q > 1e-6)
    el = np.all(np.abs(X[T, 0]) <= a + 1e-6, axis=1); z = shell.gp_xyz(X, T, rule)[el, :, 2].ravel(); v = dv[el].ravel(); step = float(Z["step"]); mid, A = [], []
    for p0, p1, q in zip(Z["p0"], Z["p1"], Z["A"]):
        dd = p1 - p0; n = max(1, int(np.ceil(np.linalg.norm(dd) / step)))
        for k in range(n):
            mid.append(np.r_[p0 + dd * (k + 0.5) / n, abs(dd[0]) > abs(dd[1]), np.linalg.norm(dd) / n]); A.append(q)
    mid, A = np.array(mid), np.array(A); rov = (mid[:, 3] > 0) & (np.abs(mid[:, 0]) <= a); M = R["material"]; K = 2.0 / (250.0 - 0.5 * a) / (2.0 * a); out = []
    for s in np.flatnonzero((np.asarray(R["relres"], float) <= CONVERGED) & (np.asarray(R["broken"]) == 0)):
        q = Z["sig"][s][el][:, :, 0].ravel(); t = q > 0; zc = np.sum(q[~t] * z[~t] * v[~t]) / np.sum(q[~t] * v[~t])
        sr = np.clip(M["E_r"] * np.clip(Z["er"][s][rov], 0.0, None), None, M["f_ru"])
        out.append((R["w_mm"][s], R["F_N"][s], K * np.sum(q[t] * (zc - z[t]) * v[t]), K * np.sum(sr * A[rov] * mid[rov, 4] * (zc - mid[rov, 2]))))
    return np.array(out)


def section_share(s="common"):
    """Where the force of the bending coupon sits at midspan: the concrete in tension and the rovings against the tests."""
    R, jobs = tension_only(); gm, Fm = cs._mean_bending(); fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained", sharey=True); rows = []
    for ax, l in zip(axes, ("c2", "m7")):
        i = jobs[s, l]; ax.plot(gm, Fm, c="black", lw=2.4, label="tests, mean"); ax.set_title(NAME[l], fontsize=10); ax.set_xlabel("deflection of the loaded line [mm]"); ax.set_xlim(0, 50)
        if not _done(i):
            continue
        q = _section_row(i)
        ax.plot(q[:, 0], q[:, 1], c=COLS[l], lw=1.6, marker="o", ms=3, label="model, $F$"); ax.plot(q[:, 0], q[:, 3], c=COLS[l], lw=1.2, ls="--", marker="s", ms=3, label="share of the rovings"); ax.plot(q[:, 0], q[:, 2], c=COLS[l], lw=1.2, ls=":", marker="^", ms=3, label="share of the concrete in tension")
        for x in (4, 10, 34):
            j = np.abs(q[:, 0] - x) < 1e-6
            if j.any():
                rows.append({"": NAME[l], "w [mm]": "%d" % x, "F model [N]": "%.0f" % q[j, 1][0], "tests, mean [N]": "%.0f" % np.interp(x, gm, Fm), "excess [N]": "%.0f" % (q[j, 1][0] - np.interp(x, gm, Fm)), "concrete in tension [N]": "%.0f" % q[j, 2][0], "rovings [N]": "%.0f" % q[j, 3][0]})
    axes[0].set_ylabel("force $F$ [N]"); axes[0].set_ylim(bottom=0); axes[0].legend(fontsize=8, loc="upper left")
    plt.show(); show(rows, "The shares at midspan")


def blind_page(law="c2", s="common", height=720):
    """The page of a set of the tension coupons with the spacing law for a notebook cell, the bending and the tension coupon behind tabs: display(blind_page("c2"))."""
    from fesolver import coupon_html as ch, coupon_jobs as cj
    R = tension_only()[0][s]; d = cj.JOBS / cj.job_id(dict(law=law, element=WEDGE, f_t=R["f_t"], G_F=R["G_F"], E_r=R["E_r"], f_ru=R["f_ru"], s_T=40.7, G_c=0.156))   # with the spacing of every wedge, the runs of bending_shift.spacing_jobs
    return ch.pair(d / "bending.json", d / "tension.json", height)


def compare(job=JOB):
    """Both coupons of the sets of the job against the tests, rupture on."""
    M = materials(job)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.0), layout="constrained")
    gm, Fm = cs._mean_bending(); qid = json.load(open(cs.ID))["m7"]
    m0 = M["m7", "own"]; g_, F_ = cs.ip.mean_curve(list(cs.REF["tension"].values()), "eps", "F_N", E_c=qid["E"], E_r=float(m0["E_r"]))[:2]
    for (name, T), gr in zip(cs.REF["tension"].items(), cs.GREYS):
        x, y = np.maximum.accumulate(np.asarray(T["eps"], float)), np.asarray(T["F_N"], float)
        x = x + (y[0] / (qid["E"] * cs.A_c + float(m0["E_r"]) * cs.A_f) if y[0] > 500.0 else 0.0)
        a.plot(1e3 * x, y / 1e3, c=gr, lw=1.0, label="test " + name)
    a.plot(1e3 * g_, F_ / 1e3, c="black", lw=2.4, label="tests, mean")
    for (name, T), gr in zip(cs.REF["bending"].items(), cs.GREYS):
        b.plot(T["w_mm"], T["F_N"], c=gr, lw=1.0, label="test " + name)
    b.plot(gm, Fm, c="black", lw=2.4, label="tests, mean")
    rows = []
    for law, s, name in SETS:
        m = M[law, s]; st = dict(c=COLS[law], ls="--" if s == "common" else "-")
        eps, F, eps_u = cs.tension(m)
        a.plot(1e3 * eps, F / 1e3, lw=2.0, label=name, **st)
        B = json.load(open(path(m, job))); w, Fb, rr, br = (np.asarray(B[k]) for k in ("w_mm", "F_N", "relres", "broken")); nc = rr > 0.0501
        b.plot(np.r_[0, w], np.r_[0, Fb], marker="o", ms=3, lw=2.0, label=name, **st)
        b.plot(w[nc], Fb[nc], "o", ms=6.5, mfc="white", mec=st["c"], ls="none")
        fr = _first_rupture(B)
        if fr is not None:
            i = int(np.argmax(br > 0)); b.plot(w[i], Fb[i], "x", ms=10, mew=2.2, c="#c62828")
        d = np.interp(gm, np.r_[0, w], np.r_[0, Fb]) - Fm
        rows.append({"": name, **{"F at %d mm [N]" % x: "%.0f" % np.interp(x, w, Fb) for x in (2, 10, 20, 30, 40)}, "first rupture [mm]": "%.0f" % fr if fr is not None else "none by 60",
                     "largest F [N]": "%.0f at %.0f mm" % (Fb[~nc].max(), w[~nc][Fb[~nc].argmax()]), "rms to the tests' mean [%]": "%.1f" % (100 * np.sqrt(np.mean(d ** 2)) / Fm.max()),
                     "steps above 5 %": "%d of %d" % (nc.sum(), len(w)), "computed in": hms(B.get("dt_s", np.nan))})
    rows.append({"": "tests, mean", **{"F at %d mm [N]" % x: "%.0f" % np.interp(x, gm, Fm) for x in (2, 10, 20, 30, 40)}, "first rupture [mm]": "they crush at 42.8, 48.9, 58.8", "largest F [N]": "", "rms to the tests' mean [%]": "", "steps above 5 %": "", "computed in": ""})
    a.set_xlabel(r"mean strain of the 300 mm gauge  [$\times10^{-3}$]"); a.set_ylabel("force $F$ [kN]"); a.set_xlim(0, 19); a.set_ylim(bottom=0)
    a.set_title("Tension coupon (point law)", fontsize=10); a.legend(fontsize=8, loc="upper left")
    b.set_xlabel("deflection of the loaded line [mm]"); b.set_ylabel("force $F$ [N]"); b.set_xlim(0, 62); b.set_ylim(bottom=0)
    b.set_title("Bending coupon (3-D FE); open: steps above the 5 % residual, cross: first roving rupture", fontsize=10); b.legend(fontsize=8, loc="upper left", ncol=2)
    plt.show()
    show(rows, "The bending coupon with the sets of this mesh")


def meshes():
    """The common set of the 30 mm mesh on the meshes and piece lengths of the test, before the search on the coarse mesh."""
    cases = ((30, 10), (30, 50), (100, 10), (100, 50))
    gm, Fm = cs._mean_bending(); fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained", sharey=True); rows = []
    shade = {(30, 10): ("#111111", "-"), (30, 50): ("#111111", ":"), (100, 10): ("#c62828", "-"), (100, 50): ("#c62828", ":")}
    for a, law in zip(ax, ("c2", "m7")):
        for (name, T), gr in zip(cs.REF["bending"].items(), cs.GREYS):
            a.plot(T["w_mm"], T["F_N"], c="#bbbbbb", lw=0.8)
        a.plot(gm, Fm, c="#777777", lw=2.0, label="tests, mean")
        for (l, p) in cases:
            f = MESH_TEST / ("bend_%s_le%g_p%g_fru1636.json" % (law, l, p))
            if not f.exists():
                continue
            B = json.load(open(f)); w, Fb, br = (np.asarray(B[k]) for k in ("w_mm", "F_N", "broken")); c, ls = shade[l, p]
            a.plot(np.r_[0, w], np.r_[0, Fb], c=c, ls=ls, lw=1.8, label="%g mm, pieces of %g mm" % (l, p))
            fr = _first_rupture(B)
            if fr is not None:
                i = int(np.argmax(br > 0)); a.plot(w[i], Fb[i], "x", ms=9, mew=2.0, c=c)
            rows.append({"law": NAME[law], "element [mm]": "%g" % l, "piece [mm]": "%g" % p, "elements": B["n_tets"], "roving pieces": B["n_bars"], **{"F at %d mm [N]" % x: "%.0f" % np.interp(x, w, Fb) for x in (10, 20, 40)},
                         "first rupture [mm]": "%.0f" % fr if fr is not None else "none by 60", "iterations": sum(B["iters"]), "steps above 5 %": "%d of %d" % ((np.asarray(B["relres"]) > 0.0501).sum(), len(w)), "computed in": hms(B.get("dt_s", np.nan))})
        a.set_title(NAME[law] + ", the common set of the 30 mm mesh; cross: first roving rupture", fontsize=10); a.set_xlabel("deflection of the loaded line [mm]"); a.set_xlim(0, 62); a.set_ylim(bottom=0); a.legend(fontsize=8, loc="upper left")
    ax[0].set_ylabel("force $F$ [N]"); plt.show()
    show(rows, "One material on the meshes and piece lengths")
