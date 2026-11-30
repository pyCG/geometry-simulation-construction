"""The rovings found on three targets at once (user, 28 Oct 2026: "find the reinforcement data, so that it matches
the tension coupon, the 3pbt and the wccm10"): E_r and the rupture strain eps_u (f_ru = E_r eps_u, the 3-D model
breaks a roving at 1.01 f_ru/E_r).

Sweeps over E_r with the rupture switched off (fru=1e6), the largest roving strain recorded per step (flag rstrain):
  tension   outputs/rov_cal/id_Er<k>.json    point law, the LC3 concrete refitted per E_r with E held at 33 500 MPa
                                              (identify_point.py Er= fru=1e6 E=33500 out=)
  3PBT      outputs/rov_cal/bend_<law>_Er<k>.json  the law with that concrete (run_bending.py ... mat=m7id id= fru=1e6 rstrain)
  FLAT_MODULE_005  outputs/rov_cal/mod_<law>_Er<k>.json   the law with the module concrete of 5.3c (E 32 701, f_t 2.81, G_F 0.164;
                                              run_flat_module.py ... mat=m7cal Er= fru=1e6 rstrain steps06=18)
The law is M7 (user, 28 Oct 2026: M7 follows the module's deflection; Cementitious2 loses convergence in the module
from 5 mm on, 40 to 60 per cent residual), law=c2 for Cementitious2.
Per target: the rms against its reference (tension: the test mean; 3PBT: the test mean to its end, 42.8 mm;
FLAT_MODULE_005: ATENA's monitor to its peak, 9.9 mm, with the module's internal force u.f_int/delta, which is the
reaction in equilibrium and stays the structure's force where a step has not converged), relative to the
reference's largest force, and the strain at which
the rovings must rupture (tension: the coupons' mean failure strain; 3PBT: the largest warp strain at the tests'
mean failure deflection 50.1 mm; FLAT_MODULE_005: the largest roving strain at ATENA's peak). E_r minimises the largest of
the three relative rms (interpolated over the sweep), so that no specimen is matched at the cost of another; the least
sum is kept for comparison. eps_u is the mean of the three strains at that E_r.
Writes outputs/rov_cal/calibration_<law>.json.
Usage: calibrate_rovings.py [law=m7|c2]"""
import json, glob, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
RC = HERE / "rov_cal"
REF = json.load(open(_paths.REFERENCE))                     # the tests' curves, laboratory data (WB_LAB_DATA)


def _sweep(pattern):
    out = {}
    for f in glob.glob(str(RC / pattern)):
        out[int(re.search(r"Er(\d+)", f).group(1)) * 1000.0] = json.load(open(f))
    return dict(sorted(out.items()))


def mean_bending(raw_to=3.0, smooth_from=4.0, n=400, win=21):
    """The notebook's bending mean (cell 5.2): raw below raw_to, smoothed beyond smooth_from."""
    cs = list(REF["bending"].values())
    xs = [np.maximum.accumulate(np.asarray(c["w_mm"], float)) for c in cs]; ys = [np.asarray(c["F_N"], float) for c in cs]
    g = np.linspace(0.0, min(x.max() for x in xs), n); m = np.array([np.interp(g, x, y) for x, y in zip(xs, ys)]).mean(0)
    sm = np.convolve(np.pad(m, (win // 2, win // 2), mode="edge"), np.ones(win) / win, mode="valid")
    t = np.clip((g - raw_to) / (smooth_from - raw_to), 0.0, 1.0)
    return g, (1 - t) * m + t * sm


def main(law="m7"):
    T, B, M = _sweep("id_Er*.json"), _sweep("bend_%s_Er*.json" % law), _sweep("mod_%s_Er*.json" % law)
    res = dict(tension={}, bending={}, module={})
    # tension: rms of the point law (computed by the identification over the whole mean, rupture off)
    Fpk_t = max(np.asarray(T[next(iter(T))]["curves"]["F_mean"]))
    eu_t = next(iter(T.values()))["eps_u_tests_mean"]
    for er, d in T.items():
        res["tension"][er] = dict(rms=d[law]["rms_kN"] * 1e3, rel=d[law]["rms_kN"] * 1e3 / Fpk_t, eps_u=eu_t)
    # 3PBT: rms against the mean to its end, warp strain at the tests' failure deflections
    gm, Fm = mean_bending()
    w_fail = [max(np.asarray(c["w_mm"])) for c in REF["bending"].values()]
    for er, d in B.items():
        w, F = np.r_[0.0, d["w_mm"]], np.r_[0.0, d["F_N"]]; e = np.r_[0.0, d["eps_r"]["max"]]
        rms = float(np.sqrt(np.mean((np.interp(gm, w, F) - Fm) ** 2)))
        res["bending"][er] = dict(rms=rms, rel=rms / Fm.max(), eps_u=float(np.interp(np.mean(w_fail), w, e)),
                                  eps_u_range=[float(np.interp(x, w, e)) for x in sorted(w_fail)])
    # FLAT_MODULE_005: rms against ATENA's monitor to its peak, roving strain at the peak
    A = REF["atena_module"]; wa, Fa = np.asarray(A["w_mm"]), np.asarray(A["F_kN"]); ipk = int(np.argmax(Fa))
    for er, d in M.items():
        Fint = np.asarray(d["F_textile_kN"]) + np.asarray(d["F_concrete_t_kN"]) + np.asarray(d["F_concrete_c_kN"])
        w, F = np.r_[0.0, d["w_mon_mm"]], np.r_[0.0, Fint]
        k = (wa > 0) & (wa <= min(wa[ipk], w.max()))
        rms = float(np.sqrt(np.mean((np.interp(wa[k], w, F) - Fa[k]) ** 2)))
        e = {a: np.r_[0.0, v["max"]] for a, v in d["eps_r"].items()}
        res["module"][er] = dict(rms=rms, rel=rms / Fa.max(), eps_u=float(max(np.interp(wa[ipk], w, v) for v in e.values())),
                                 eps_u_by_area={a: float(np.interp(wa[ipk], w, v)) for a, v in e.items()}, complete=bool(w.max() >= wa[ipk]))
    # E_r: the sum of the relative rms, each interpolated over the sweep (linear in E_r)
    keys = [k for k in res if len(res[k]) >= 2]
    grid = np.linspace(max(min(res[k]) for k in keys), min(max(res[k]) for k in keys), 301)   # the range all targets cover
    def interp(key, q):
        ers = np.array(sorted(res[key])); return np.interp(grid, ers, [res[key][x][q] for x in ers])
    tot = sum(interp(k, "rel") for k in keys)
    worst = np.max([interp(k, "rel") for k in keys], axis=0)
    er_best = float(grid[np.argmin(worst)])
    best = dict(E_r=er_best, rel_worst=float(worst.min()), E_r_least_sum=float(grid[np.argmin(tot)]),
                rel_at_best={k: float(np.interp(er_best, grid, interp(k, "rel"))) for k in keys},
                targets=keys, per_target={k: float(grid[np.argmin(interp(k, "rel"))]) for k in keys},
                eps_u={k: float(np.interp(er_best, sorted(res[k]), [res[k][x]["eps_u"] for x in sorted(res[k])])) for k in keys})
    best["eps_u_mean"] = float(np.mean(list(best["eps_u"].values())))
    best["f_ru"] = best["E_r"] * best["eps_u_mean"] / 1.01           # the 3-D model breaks a roving at 1.01 f_ru/E_r
    out = dict(sweeps={k: {str(int(er)): v for er, v in d.items()} for k, d in res.items()}, best=best,
               grid=grid.tolist(), rel={k: interp(k, "rel").tolist() for k in keys}, rel_sum=tot.tolist(), rel_worst=worst.tolist(),
               law=law, note="rovings found on the tension coupon, the 3PBT and FLAT_MODULE_005 (calibrate_rovings.py)")
    json.dump(out, open(RC / ("calibration_%s.json" % law), "w"), indent=1)
    for k, d in res.items():
        for er, v in d.items():
            print("%-8s E_r %6.0f  rms %8.2f  rel %.3f  eps_u %.4f" % (k, er, v["rms"], v["rel"], v["eps_u"]))
    print("best E_r %.0f MPa (least worst misfit %.3f: %s; least sum at %.0f; per target %s); eps_u %s -> mean %.4f, f_ru %.0f MPa"
          % (er_best, best["rel_worst"], {k: round(v, 3) for k, v in best["rel_at_best"].items()}, best["E_r_least_sum"],
             {k: round(v) for k, v in best["per_target"].items()}, {k: round(v, 4) for k, v in best["eps_u"].items()}, best["eps_u_mean"], best["f_ru"]))
    return out


if __name__ == "__main__":
    main(next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("law=")), "m7"))
