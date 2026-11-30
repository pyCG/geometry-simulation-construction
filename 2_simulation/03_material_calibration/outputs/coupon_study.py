"""The WB2.0 coupons with M7 for rovings of the user's choice, against the tests (notebook cg_solver_fe, Section 5.6;
user, 28 Oct 2026: "with these values of reinforcement, simulate the tension and 3pbt coupon").

The concrete is that of mat (f_t, f_c, G_F, the M7 constants through module_calibration.m7_constants as for the
module) with E 33 500 MPa of the prisms; without f_t in mat, the coupons' M7 of record (outputs/point_identification.json,
k1, c17, h0 fitted on the tension mean with the found rovings of 5.1). The rovings are linear to f_ru and break at
1.01 f_ru/E_r, as in the 3-D model.
run(mat, recalculate=False): the tension coupon as the point law (18) (seconds) and the bending coupon in 3-D
(run_bending.py mat=m7id ft= Gf= fc= Er= fru=, 39 steps, 0.2 mm to 2 mm then 2 mm to 60 mm, about 2 min), cached in
outputs/coupon_study/ under the values; mat is the dictionary of Section 5.5.
compare(mat): both coupons against the tests and their means.
mat["law"] = "c2": Cementitious2 instead of M7 (Hordijk over w_c = 5.14 G_F/f_t in the point law, run_bending.py mat=c2id)."""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent                   # outputs/
STUDY = HERE / "coupon_study"
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
import identify_point as ip                               # noqa: E402  the point law and the tension mean
import module_calibration as mc                           # noqa: E402  the M7 constants of (E, f_t, f_c, G_F)
from module_study import hms, show, _f                    # noqa: E402  a computation time as 0h30m20s, a table
REF = ip.REF
C = REF["coupon"]; A_c, A_f = C["b"] * C["h"], C["n_r"] * C["A_r"]
ID = HERE / "point_identification.json"
GREYS = ["#555555", "#888888", "#aaaaaa", "#bbbbbb"]
NAME = dict(m7="M7", c2="Cementitious2")


def _law(mat):
    return mat.get("law", "m7")


def _tag(mat):
    c = ("ft%g_fc%g_Gf%g_" % (mat["f_t"], mat["f_c"], mat["G_F"])) if "f_t" in mat else ""
    return c + "Er%.0f_fru%g" % (mat["E_r"], mat["f_ru"]) + ("_ecp%g" % (1e3 * mat["eps_cp"]) if mat.get("eps_cp") else "") + ("_eqv" if mat.get("equiv") else "")


def concrete(mat):
    """E, k1, c17, h0 of the coupons' M7: the concrete of mat with the prisms' E, else that of record."""
    q = json.load(open(ID))["m7"]
    if "f_t" not in mat:
        return q["E"], q["k1"], q["c17"], q["h0"]
    if mat.get("equiv"):                                  # the constants at the band of the point law
        b = mc.m7_band(q["E"], float(mat["f_t"]), float(mat["f_c"]), float(mat["G_F"]), q["h_point"]); return q["E"], b["k1"], b["c17"], b["h0"]
    return (q["E"],) + tuple(mc.m7_constants(q["E"], float(mat["f_t"]), float(mat["f_c"]), float(mat["G_F"])))


def tension(mat):
    """The point law with the concrete and the rovings of mat, on the strain grid to 2 %."""
    q = json.load(open(ID))["m7"]
    E_r, f_ru = float(mat["E_r"]), float(mat["f_ru"]); eps_u = 1.01 * f_ru / E_r
    eps = np.linspace(0.0, 0.02, 801)[1:]
    sig_r = np.where(eps <= f_ru / E_r, E_r * eps, np.where(eps <= eps_u, f_ru, 0.01 * f_ru))
    if _law(mat) == "c2":
        f_t, e_cr = float(mat["f_t"]), float(mat["f_t"]) / q["E"]
        sig_c = np.where(eps <= e_cr, q["E"] * eps, f_t * ip.hordijk((eps - e_cr) * q["h_point"] / (5.14 * float(mat["G_F"]) / f_t)))
    else:
        E, k1, c17, h0 = concrete(mat)
        sig_c = ip.sigma_m7(eps, E, k1, c17, h0, q["h_point"])
    F = A_c * sig_c + A_f * sig_r
    return eps, F, eps_u


def run(mat, recalculate=False):
    """Both coupons for the rovings of mat; the bending run cached, the point law recomputed (seconds)."""
    STUDY.mkdir(exist_ok=True)
    out = STUDY / ("bend_%s_%s.json" % (_law(mat), _tag(mat)))
    if out.exists() and not recalculate:
        stale = [p.name for p in (HERE / "run_bending.py", ID, _paths.SOLVER / "outputs" / "module_calibration.py") if p.stat().st_mtime > out.stat().st_mtime]
        if stale:
            print("WARNING: %s is older than %s; set RECALCULATE = True to run it again" % (out.name, ", ".join(stale)))
        return json.load(open(out))
    cmd = [sys.executable, str(HERE / "run_bending.py"), "1.0", "40", "30", "60", "iter", "10", str(out.relative_to(HERE)), "4", "implicit",
           "mat=%sid" % _law(mat), "steps=fine", "rstrain", "snap", "Er=%r" % float(mat["E_r"]), "fru=%r" % float(mat["f_ru"])]
    if "f_t" in mat and _law(mat) == "m7":
        concrete(mat)                                     # the constants into the cache before the run reads them
    if "f_t" in mat:
        cmd += ["ft=%r" % float(mat["f_t"]), "fc=%r" % float(mat["f_c"]), "Gf=%r" % float(mat["G_F"])]
    if mat.get("eps_cp"):
        cmd.append("ecp=%r" % float(mat["eps_cp"]))
    if mat.get("equiv"):
        cmd.append("equiv")
    print("running the bending coupon with %s, 39 steps (about 0h02m00s) ..." % NAME[_law(mat)], flush=True)
    t0, tail = time.time(), []
    with subprocess.Popen(cmd, cwd=_paths.SOLVER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        for line in p.stdout:
            tail = (tail + [line.rstrip()])[-40:]
    if p.returncode:
        print("\n".join(tail)); raise RuntimeError("run_bending.py failed (exit %d)" % p.returncode)
    print("done in %s, outputs/%s" % (hms(time.time() - t0), out.relative_to(HERE)))
    return json.load(open(out))


def _mean_bending(raw_to=3.0, smooth_from=4.0, n=400, win=21):
    cs = list(REF["bending"].values())
    xs = [np.maximum.accumulate(np.asarray(c["w_mm"], float)) for c in cs]; ys = [np.asarray(c["F_N"], float) for c in cs]
    g = np.linspace(0.0, min(x.max() for x in xs), n); m = np.array([np.interp(g, x, y) for x, y in zip(xs, ys)]).mean(0)
    sm = np.convolve(np.pad(m, (win // 2, win // 2), mode="edge"), np.ones(win) / win, mode="valid")
    t = np.clip((g - raw_to) / (smooth_from - raw_to), 0.0, 1.0)
    return g, (1 - t) * m + t * sm


def compare(*mats):
    """Tension (left) and bending (right) against the tests, one or more materials (colour: law, dashed: common set)."""
    from module_study import label, style
    qid = json.load(open(ID))["m7"]
    m0 = mats[0]
    g_, F_ = ip.mean_curve(list(REF["tension"].values()), "eps", "F_N", E_c=qid["E"], E_r=float(m0["E_r"]))[:2]   # preloads as strain shifts
    e_m, F_m = 1e3 * g_, F_ / 1e3
    gm, Fm = _mean_bending()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.0), layout="constrained")
    a, b = ax
    for (name, T), gr in zip(REF["tension"].items(), GREYS):
        x, y = np.maximum.accumulate(np.asarray(T["eps"], float)), np.asarray(T["F_N"], float)
        x = x + (y[0] / (qid["E"] * A_c + float(m0["E_r"]) * A_f) if y[0] > 500.0 else 0.0)
        a.plot(1e3 * x, y / 1e3, c=gr, lw=1.0, label=f"test {name}")
    a.plot(e_m, F_m, c="black", lw=2.4, label="tests, mean")
    for (name, T), gr in zip(REF["bending"].items(), GREYS):
        b.plot(T["w_mm"], T["F_N"], c=gr, lw=1.0, label=f"test {name}")
    b.plot(gm, Fm, c="black", lw=2.4, label="tests, mean")
    Ft = [max(T["F_N"]) / 1e3 for T in REF["tension"].values()]
    eu_tests = ip.failure_strain(qid["E"], float(m0["E_r"]))[1]
    pts = (2, 10, 20, 30, 40)
    rows_t, rows_b, rows_f = [], [], []
    for mat in mats:
        st, lab = style(mat), label(mat)
        eps, F, eps_u = tension(mat)
        B = json.load(open(STUDY / ("bend_%s_%s.json" % (_law(mat), _tag(mat)))))
        a.plot(1e3 * eps, F / 1e3, lw=2.0, label=lab, **st)
        w, Fb, rr, br = (np.asarray(B[k]) for k in ("w_mm", "F_N", "relres", "broken")); nc = rr > 0.0501
        b.plot(np.r_[0, w], np.r_[0, Fb], marker="o", ms=3, lw=2.0, label=lab, **st)
        b.plot(w[nc], Fb[nc], "o", ms=6.5, mfc="white", mec=st["c"], ls="none")
        if (br > 0).any():
            i = int(np.argmax(br > 0)); b.plot(w[i], Fb[i], "x", ms=10, mew=2.2, c="#c62828")
        rms_t = np.sqrt(np.mean((np.interp(e_m, 1e3 * eps, F / 1e3) - F_m) ** 2))
        d_b = np.interp(gm, np.r_[0, w], np.r_[0, Fb]) - Fm
        rms_b, rms_c, rms_r = (np.sqrt(np.mean(d_b[k] ** 2)) for k in (gm >= 0, gm <= 20.0, gm > 20.0))
        rows_t.append({"": lab, "failure strain [%]": "%.2f" % (100 * eps_u), "failure force [kN]": "%.1f" % (F[eps <= eps_u].max() / 1e3)})
        rows_b.append(dict({"": lab}, **{"F at %d mm [N]" % x: "%.0f" % np.interp(x, w, Fb) for x in pts},
                           **{"failure at [mm]": _f(w[np.argmax(br > 0)] if (br > 0).any() else np.nan, "%.0f") + " (first rupture)",
                              "largest F [N]": "%.0f at %.0f mm (converged)" % (Fb[~nc].max(), w[~nc][Fb[~nc].argmax()])}))
        rows_f += [{"material": lab, "coupon": "tension (point law)", "rms to the mean": "%.2f kN" % rms_t,
                    "rms / largest force of the mean [%]": "%.1f" % (100 * rms_t / F_m.max()), "rms to 20 mm": "–", "rms beyond 20 mm": "–",
                    "steps above 5 %": "–", "computed in": "–"},
                   {"material": lab, "coupon": "bending (3-D FE)", "rms to the mean": "%.0f N" % rms_b,
                    "rms / largest force of the mean [%]": "%.1f" % (100 * rms_b / Fm.max()), "rms to 20 mm": "%.0f N" % rms_c,
                    "rms beyond 20 mm": "%.0f N" % rms_r, "steps above 5 %": "%d of %d" % (int(nc.sum()), len(w)), "computed in": hms(B.get("dt_s", np.nan))}]
    a.set_xlabel(r"mean strain of the 300 mm gauge  [$\times10^{-3}$]"); a.set_ylabel("force $F$ [kN]"); a.set_xlim(0, 19); a.set_ylim(bottom=0)
    a.set_title("Tension coupon (point law)", fontsize=10); a.legend(fontsize=8, loc="upper left")
    b.set_xlabel("deflection of the loaded line [mm]"); b.set_ylabel("force $F$ [N]"); b.set_xlim(0, 62); b.set_ylim(0, 1300)
    b.set_title("Bending coupon (3-D FE); open: steps above the 5 % residual, cross: first roving rupture", fontsize=10)
    b.legend(fontsize=8, loc="upper left", ncol=2)
    plt.show()
    show(rows_t + [{"": "test " + n, "failure strain [%]": "%.2f" % (100 * e), "failure force [kN]": "%.1f" % f} for n, e, f in zip(REF["tension"], eu_tests, Ft)]
         + [{"": "tests, mean", "failure strain [%]": "%.2f" % (100 * np.mean(eu_tests)), "failure force [kN]": "%.1f" % np.mean(Ft)}],
         "Tension coupon (point law), rupture of the rovings")
    rows_b.append(dict({"": "tests, mean"}, **{"F at %d mm [N]" % x: "%.0f" % np.interp(x, gm, Fm) for x in pts}, **{"failure at [mm]": "", "largest F [N]": ""}))
    for n, T in REF["bending"].items():
        wt, Ft_ = np.asarray(T["w_mm"]), np.asarray(T["F_N"])
        rows_b.append(dict({"": "test " + n}, **{"F at %d mm [N]" % x: "%.0f" % np.interp(x, np.maximum.accumulate(wt), Ft_) for x in pts},
                           **{"failure at [mm]": "%.1f" % wt.max(), "largest F [N]": "%.0f" % Ft_.max()}))
    show(rows_b, "Bending coupon (3-D FE)")
    show(rows_f, "Misfit to the tests' mean (tension to %.2f %%, bending to %.1f mm)" % (e_m.max() / 10, gm.max()))
