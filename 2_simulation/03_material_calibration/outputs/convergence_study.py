"""Mesh convergence of the calibration (user, 30 Oct 2026: "You can combine the calibration with a convergence test").

The bending coupon of each found material (M7 alone, Cementitious2 alone, the common set with both laws) on meshes of
the element size L_E, the calibration's 30 mm among them, rupture off as in the calibration, both laws equivalent at
the bands of each mesh (docs/material_equivalence.md). The calibration is mesh-converged where the misfit against the
tests' mean and the forces do not change with the element size.
run(mats, recalculate=False, procs=4): the runs not cached, procs at a time -> outputs/convergence_study/;
plot(mats): the curves per material and mesh against the tests' mean, the misfit against the element size, a table;
tested(): the materials of the mesh test of 30 Oct 2026, which made the 30 mm mesh the default."""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent                   # outputs/
STUDY = HERE / "convergence_study"
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
import material_study as ma, coupon_study as cs, module_calibration as mc   # noqa: E402
from module_study import COLS, NAME, hms, label, show, style, _f        # noqa: E402
L_E = (40.0, 30.0, 20.0, 15.0)                            # element sizes [mm]; 30 is the calibration's


def geo(l_e):
    """The default coupon with the element size l_e (run_bending.py flag geo=)."""
    STUDY.mkdir(exist_ok=True)
    f = STUDY / ("geo_le%g.json" % l_e); f.write_text(json.dumps(dict(l_e=float(l_e)))); return f


def tested():
    """The four materials of the mesh test of 30 Oct 2026, the grid's sets (f_t 3.50 and 3.60 MPa), whose runs are
    kept here: from 30 to 15 mm the forces changed by at most 4 per cent, so the 30 mm mesh is the default of every
    calibration since (user, 1 Nov 2026: "let the converged mesh be the default") and the test is not repeated."""
    q = dict(E=33500.0, f_c=89.5, equiv=True)
    return [dict(q, law="m7", set="own", f_t=3.5, G_F=0.9, E_r=119000.0, f_ru=1647.8),
            dict(q, law="m7", set="common", f_t=3.6, G_F=0.9, E_r=117000.0, f_ru=1627.2),
            dict(q, law="c2", set="own", f_t=3.5, G_F=1.03, E_r=114000.0, f_ru=1597.4),
            dict(q, law="c2", set="common", f_t=3.6, G_F=0.9, E_r=117000.0, f_ru=1627.2)]


def path(mat, l_e):
    return STUDY / ("bend_%s_%s_le%g.json" % (mat.get("law", "m7"), cs._tag(mat), l_e))


def run(mats, recalculate=False, procs=4):
    """The bending coupon of every material on every mesh, rupture off."""
    todo = [(m, l) for m in mats for l in L_E if recalculate or not path(m, l).exists()]
    if not todo:
        return
    kn = {l: ma.coupon_band(geo(l))["knots"] for l in L_E}
    mc.prepare([a for m, l in todo for a in mc.mesh_args(float(m["E"]), float(m["f_t"]), float(m["f_c"]), float(m["G_F"]), m.get("law", "m7"), kn[l])])
    nt = str(max(1, 10 // procs))
    env = dict(os.environ, OMP_NUM_THREADS=nt, OPENBLAS_NUM_THREADS=nt, MKL_NUM_THREADS=nt, MPLBACKEND="Agg")
    print("running %d bending coupons, %d at a time ..." % (len(todo), procs), flush=True)
    run_, t0 = [], time.time()
    while todo or run_:
        while todo and len(run_) < procs:
            m, l = todo.pop(0); out = path(m, l)
            cmd = [sys.executable, str(HERE / "run_bending.py"), "1.0", "40", "30", "60", "iter", "10", str(out), "4", "implicit", "mat=%sid" % m.get("law", "m7"),
                   "steps=fine", "rstrain", "Er=%r" % float(m["E_r"]), "fru=1e6", "ft=%r" % float(m["f_t"]), "Gf=%r" % float(m["G_F"]), "fc=%r" % float(m["f_c"]),
                   "equiv", "geo=%s" % geo(l)]
            run_.append((m, l, subprocess.Popen(cmd, cwd=_paths.SOLVER, env=env, stdout=open(out.with_suffix(".log"), "w"), stderr=subprocess.STDOUT)))
        time.sleep(5)
        for r in [r for r in run_ if r[2].poll() is not None]:
            run_.remove(r)
            print("%s, element %g mm: exit %d, %s" % (label(r[0]), r[1], r[2].returncode, hms(time.time() - t0)), flush=True)


def plot(mats):
    """Per material the curves on every mesh against the tests' mean; the misfit against the element size; a table."""
    gm, Fb = cs._mean_bending()
    n = len(mats); fig, ax = plt.subplots(1, n + 1, figsize=(4.0 * (n + 1), 3.8), layout="constrained", squeeze=False)
    shade = dict(zip(L_E, (0.35, 0.6, 0.8, 1.0)))
    rows = []
    for a, m in zip(ax[0], mats):
        a.plot(gm, Fb, c="black", lw=2.2, label="tests' mean")
        mis = []
        for l in L_E:
            f = path(m, l)
            if not f.exists():
                mis.append(np.nan); continue
            R = json.load(open(f)); w, F = np.r_[0.0, R["w_mm"]], np.r_[0.0, R["F_N"]]
            st = style(m); a.plot(w, F, lw=1.5, ls=st["ls"], c=st["c"], alpha=shade[l], label="%g mm" % l)
            rel = float(np.sqrt(np.mean((np.interp(gm, w, F) - Fb) ** 2)) / Fb.max()); mis.append(rel)
            rr = np.asarray(R.get("relres", []), float)
            rows.append({"material": label(m), "element [mm]": "%g" % l, "elements": R.get("n_tets"), "misfit [%]": "%.1f" % (100 * rel),
                         "F at 10 mm [N]": "%.0f" % np.interp(10, w, F), "F at 20 mm [N]": "%.0f" % np.interp(20, w, F), "F at 40 mm [N]": "%.0f" % np.interp(40, w, F),
                         "steps above 5 %": "%d of %d" % ((rr > 0.0501).sum(), len(rr)), "computed in": hms(R.get("dt_s", np.nan))})
        ax[0, -1].plot(L_E, 100 * np.asarray(mis), marker="o", **style(m), label=label(m))
        a.set_title(label(m), fontsize=10); a.set_xlabel("$w$ [mm]"); a.set_ylabel("$F$ [N]"); a.set_xlim(0, 62); a.legend(fontsize=7)
    b = ax[0, -1]; b.set_xlabel("element size [mm]"); b.set_ylabel("misfit to the tests' mean [%]"); b.invert_xaxis(); b.set_ylim(bottom=0)
    b.axvline(30, c="grey", ls=":", lw=1); b.legend(fontsize=7); b.set_title("misfit against the element size", fontsize=10)
    plt.show()
    show(rows, "Mesh convergence of the calibration: the found materials on the bending coupon, rupture off (30 mm the calibration's mesh)")


def through_depth():
    """The job of 2 Nov 2026 in the app (calibration/WB2.0-LC3/job_calibration/job_002): the bending coupon, common set of
    Cementitious2, on 30, 15 and 7.5 mm, the last the first mesh with two elements through the depth, and the 7.5 mm mesh with
    every element at the 20 mm band (run_bending.py bandfix=20, stopped at 36 mm); the table and the curves."""
    import re
    import matplotlib.pyplot as plt
    from module_study import hms, show
    root = _paths.PROJECT
    R = json.load(open(root / "job_calibration" / "job_002" / "result.json")); rows = R["studies"][0]["rows"]
    show([{"l_e [mm]": "%g" % r["l_e"], "elements": r["elements"], "F at 10 mm [N]": "%.0f" % r["F10"], "F at 40 mm [N]": "%.0f" % r["F40"], "misfit [%]": "%.1f" % (100 * r["misfit"]),
           "change against 7.5 mm [%]": "%.1f" % (100 * r["change"]), "steps above 5 %": "%d of %d" % (r["bad"], r["steps"]), "top face over 40 mm at the tests' failure [‰]": "%.2f" % (1e3 * r["eps_face"]), "computed in": hms(r["dt_s"])} for r in rows],
         "Bending coupon through the depth, " + R["studies"][0]["label"])
    t = (HERE / "mesh_band_check" / "bend_c2_le7.5_band20.log").read_text()
    m = re.findall(r"disp=([\d.]+) mm\s+reaction=-?([\d.]+)", t)
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.plot(R["mean"]["x"], R["mean"]["F"], c="black", lw=2.4, label="tests, mean")
    for r, c in zip(rows, ("#90caf9", "#1e88e5", "#ef6c00")):
        ax.plot(r["w"], r["F"], c=c, lw=1.8, label="%g mm, %d elements" % (r["l_e"], r["elements"]))
    ax.plot([0.0] + [float(a) for a, _ in m], [0.0] + [float(b) for _, b in m], c="#ef6c00", ls="--", lw=1.6, label="7.5 mm, every element at the 20 mm band")
    ax.set_xlabel("$w$ [mm]"); ax.set_ylabel("$F$ [N]"); ax.set_xlim(0, 62); ax.legend(fontsize=8)
    plt.show()
