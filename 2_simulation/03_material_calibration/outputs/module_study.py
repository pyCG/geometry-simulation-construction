"""The module FLAT_MODULE_005 with M7 for a material of the user's choice, against ATENA's monitor (notebook
cg_solver_fe, Section 5.5; user, 28 Oct 2026: "for the M7 and the module, give me the option to change the
material and rerun the model and compare to the WCCM10").

run(mat, steps=30, recalculate=False): the module through run_flat_module.py mat=m7cal with the flags E= ft= fc= Gf= Er=
fru= (the concrete through module_calibration.m7_constants: k1 and c17 so that the uniaxial peaks are f_t and f_c,
h0 so that the softening over a 20 mm band dissipates G_F; the rovings linear to f_ru, broken at 1.01 f_ru/E_r),
the ATENA-density mesh with the deck's rovings, steps of 0.6 mm. Cached in outputs/module_study/ under a name made
of the values; read unless recalculate=True or no cache; a cache older than the solver files is read with a warning.
compare(mat, steps=30): ATENA and this run with its split, the ratio to ATENA, and a table of every cached run.
mat["law"] = "c2": Cementitious2 instead of M7 (run_flat_module.py mat=c2cal, the same flags).
campaign(mats, steps=30, procs=4): the modules FLAT_MODULE_001 to 006 (MODULES holds their cache keys) for each material, in
parallel; campaign_plot(mats): one plot per module against ATENA's monitor (user, 29 Oct 2026: "run WCCM1 up to 10,
for Cem2 and M7 and compare with ATENA. 1 plot for each WCCM" / "run 6 distinct modules, add the 12"). The runs keep their
snapshots (flag snap: displacements and broken pieces per step) for failure_study."""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent                   # outputs/
STUDY = HERE / "module_study"
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
REF = json.load(open(_paths.REFERENCE))                     # the tests' curves, laboratory data (WB_LAB_DATA)
SOURCES = [HERE / "run_flat_module.py", _paths.SOLVER / "outputs" / "module_calibration.py", _paths.SOLVER / "fesolver" / "nonlinear.py", _paths.SOLVER / "fesolver" / "microplane.py", _paths.SOLVER / "fesolver" / "cementitious2.py"]
KEYS = (("E", "E", "%.0f"), ("f_t", "ft", "%g"), ("f_c", "fc", "%g"), ("G_F", "Gf", "%g"), ("E_r", "Er", "%.0f"), ("f_ru", "fru", "%g"))
NAME = dict(m7="M7", c2="Cementitious2")


COLS = dict(m7="#00838f", c2="#ef6c00")


def label(mat):
    """M7 · own, Cementitious2 · common, ...: the law and the input set of a material."""
    return NAME[mat.get("law", "m7")] + (" · " + mat["set"] if mat.get("set") else "")


def style(mat):
    """Colour by the law, dashed for the common input set."""
    return dict(c=COLS[mat.get("law", "m7")], ls="--" if mat.get("set") == "common" else "-")


def hms(sec):
    """A computation time as 0h30m20s."""
    if sec != sec:
        return "not recorded"
    sec = int(round(sec)); return "%dh%02dm%02ds" % (sec // 3600, sec % 3600 // 60, sec % 60)


def show(rows, caption=None, index=None):
    """rows (one dict per row, values formatted) as a table: HTML in the notebook, text in a terminal."""
    import pandas as pd
    df = pd.DataFrame(rows)
    if len(df.columns) and all(isinstance(c, tuple) for c in df.columns):   # (group, column): a two-level header
        df.columns = pd.MultiIndex.from_tuples(df.columns)
    if index:
        df = df.set_index(index)
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import display
            st = df.style.format(na_rep="–").set_table_styles([dict(selector="caption", props="caption-side: top; font-weight: bold; text-align: left")])
            st = st.set_caption(caption) if caption else st
            display(st if index else st.hide(axis="index"))
            return
    except ImportError:
        pass
    print((caption + "\n" if caption else "") + df.to_string(index=bool(index), na_rep="–") + "\n")


def _f(v, fmt):
    """A value formatted, or a dash where there is none."""
    return "–" if v is None or v != v else fmt % v

UNITS = dict(E="MPa", f_t="MPa", f_c="MPa", G_F="N/mm", E_r="MPa", f_ru="MPa")


SOLVERS = {None: [], "substep": ["substep=5", "nostall"], "arc": ["arc"]}   # the deck's scheme; steps halved to 1/32 when not
                                                          # converged, the stall test off; arc-length control (snap-back)


MODULES = ("002", "004", "006", "008", "010", "012")     # keys of the cached runs: the distinct modules by their run number before the renumbering of 2026-11-02, the run now is key // 2
                                                          # (and from 002 on the ATENA monitor) byte for byte
ATENA_DECKS = _paths.ATENA                               # not published (WB_ATENA_DATA)


def name(module):
    """The name of the module of a cache key of MODULES."""
    return "FLAT_MODULE_%03d" % (int(module) // 2)


def setup(module="010"):
    """The module's mesh at ATENA's density (22.5 mm, outputs/build_module_setup.py) with the deck's rovings."""
    return "wccm10_module_setup_fine_deck.npz" if module == "010" else "wccm_%s_setup_fine_deck.npz" % module


def atena(module="010"):
    """ATENA's monitor of the module: deflection [mm], force [kN]."""
    if module == "010":
        A = REF["atena_module"]; return np.asarray(A["w_mm"]), np.asarray(A["F_kN"])
    d = np.load(HERE / setup(module)); return np.abs(np.asarray(d["atena_w"], float)), np.abs(np.asarray(d["atena_F"], float))


def cache_path(mat, steps=30, solver=None, module="010"):
    return STUDY / (("" if module == "010" else "wccm%s_" % module) + mat.get("law", "m7") + "_" + "_".join(flag + fmt % mat[k] for k, flag, fmt in KEYS)
                    + ("_ecp%g" % (1e3 * mat["eps_cp"]) if mat.get("eps_cp") else "") + ("_eqv" if mat.get("equiv") else "") + "_n%d" % steps + ("_" + solver if solver else "") + ".json")


def _cmd(mat, steps, solver, out, module):
    cmd = [sys.executable, str(HERE / "run_flat_module.py"), str(steps), "arc" if solver == "arc" else "iter", "10", "40", str(out.relative_to(HERE)), "5e-2", "4",
           "implicit", "setup=" + setup(module), "mat=%scal" % mat.get("law", "m7"), "rstrain", "snap"] + ["%s=%r" % (flag, float(mat[k])) for k, flag, _ in KEYS]
    cmd += ["ecp=%r" % float(mat["eps_cp"])] if mat.get("eps_cp") else []
    cmd += ["equiv"] if mat.get("equiv") else []
    cmd += [a for a in SOLVERS[solver] if a != "arc"]
    if steps != 30:
        cmd.append("steps06=%d" % steps)                  # keep the 0.6 mm step of ATENA
    return cmd


def _record(out, mat, steps, solver, module="010"):
    W = json.load(open(out)); W["input"] = dict(mat, steps=steps, solver=solver, module=module)
    json.dump(W, open(out, "w"), indent=1)
    return W


def run(mat, steps=30, recalculate=False, solver=None):
    """The module with M7 and the material ``mat`` (keys E, f_t, f_c, G_F, E_r, f_ru), ``steps`` steps of 0.6 mm;
    ``solver``: None = the deck's scheme (best iterate kept when a step does not converge), "substep" = such a step
    halved down to 1/32 from the last converged state, "arc" = arc-length control instead of the displacement."""
    out = cache_path(mat, steps, solver)
    if out.exists() and not recalculate:
        stale = [p.name for p in SOURCES if p.stat().st_mtime > out.stat().st_mtime]
        if stale:
            print("WARNING: %s is older than %s; set RECALCULATE = True to run it again" % (out.name, ", ".join(stale)))
        return json.load(open(out))
    STUDY.mkdir(exist_ok=True)
    cmd = _cmd(mat, steps, solver, out, "010")
    print("running the module with %s, %d steps of 0.6 mm (about %s) ..." % (NAME[mat.get("law", "m7")], steps, hms(60 * max(1, round(0.5 * steps)))), flush=True)
    t0, tail = time.time(), []
    with subprocess.Popen(cmd, cwd=_paths.SOLVER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        for line in p.stdout:
            tail = (tail + [line.rstrip()])[-40:]
            if line.lstrip().startswith(("step", "done", "sub-step", "smallest", "inc")):
                print(line.rstrip(), flush=True)
    if p.returncode:
        print("\n".join(tail)); raise RuntimeError("run_flat_module.py failed (exit %d)" % p.returncode)
    W = _record(out, mat, steps, solver)
    print("done in %s, outputs/%s" % (hms(time.time() - t0), out.relative_to(HERE)))
    return W


def _curves(W):
    w, F, rr, br = (np.r_[0.0, W[k]] for k in ("w_mon_mm", "F_kN", "relres", "broken"))
    if len(W.get("F_concrete_t_kN") or []) == len(W["F_kN"]):
        Fi = np.r_[0.0, np.asarray(W["F_textile_kN"]) + np.asarray(W["F_concrete_t_kN"]) + np.asarray(W["F_concrete_c_kN"])]
    else:                                                 # no split recorded (arc-length): the reaction
        Fi = F.copy()
    return w, F, Fi, rr, br


def _metrics(W):
    """F at 3, 6 and 9.9 mm, the rms of the internal force against ATENA to its peak over its peak, the first rupture."""
    A = REF["atena_module"]; wa, Fa = np.asarray(A["w_mm"]), np.asarray(A["F_kN"]); ipk = int(np.argmax(Fa))
    w, F, Fi, rr, br = _curves(W)
    k = (wa > 0) & (wa <= min(wa[ipk], w.max()))
    at = lambda x: np.interp(x, w, F) if w.max() >= x else np.nan   # noqa: E731, blank beyond the last step
    return dict(F3=at(3.0), F6=at(6.0), F99=at(wa[ipk]),
                rel=100 * np.sqrt(np.mean((np.interp(wa[k], w, Fi) - Fa[k]) ** 2)) / Fa.max(),
                rupt=(w[np.argmax(br > 0)] if (br > 0).any() else np.nan), peak=Fi.max(), w_peak=w[Fi.argmax()], nc=int((rr[1:] > 0.0501).sum()), n=len(rr) - 1)


def compare(*mats, steps=30, cached=False):
    """ATENA and the runs of mats (colour: law, dashed: common set); the split of the first run stacked (textile,
    concrete in tension, in compression); right, the force over ATENA's to its peak; with cached, every cached run."""
    A = REF["atena_module"]; wa, Fa = np.asarray(A["w_mm"]), np.asarray(A["F_kN"]); ipk = int(np.argmax(Fa))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained", gridspec_kw=dict(width_ratios=[1.6, 1]))
    a, b = ax
    rows = [{"": "ATENA", "F at 3 mm [kN]": "%.2f" % np.interp(3.0, wa, Fa), "F at 6 mm [kN]": "%.2f" % np.interp(6.0, wa, Fa),
             "F at %.1f mm [kN]" % wa[ipk]: "%.2f" % Fa[ipk], "largest F [kN]": "%.2f at %.1f mm" % (Fa[ipk], wa[ipk]), "rms to ATENA's peak [%]": "–",
             "first roving rupture [mm]": "–", "steps above 5 %": "–", "computed in": "–"}]
    for n, mat in enumerate(mats):
        W = json.load(open(cache_path(mat, steps)))
        w, F, Fi, rr, br = _curves(W); nc = rr > 0.0501; st, lab = style(mat), label(mat)
        if n == 0 and len(W.get("F_concrete_t_kN") or []) == len(W["F_kN"]):
            ft_, fct, fcc = (np.r_[0.0, W[k]] for k in ("F_textile_kN", "F_concrete_t_kN", "F_concrete_c_kN"))
            a.stackplot(w, ft_, fct, fcc, colors=("#1565c0", "#e53935", "#bdbdbd"), alpha=0.35,
                        labels=(r"%s: textile $u\cdot f_r/\delta$" % lab, "concrete, tensile principal stresses", "concrete, compressive principal stresses"))
        a.plot(w, F, marker="o", ms=3, lw=1.6, label=lab, **st)
        a.plot(w[nc], F[nc], "o", ms=6, mfc="white", mec=st["c"], ls="none")
        if (br > 0).any():
            i = int(np.argmax(br > 0)); a.plot(w[i], F[i], "x", ms=10, mew=2.2, c="#c62828")
        k = (w > 0) & (w <= wa[ipk])
        b.plot(w[k], F[k] / np.interp(w[k], wa, Fa), marker="o", ms=3, lw=1.6, label=lab, **st)
        m = _metrics(W)
        rows.append({"": lab, "F at 3 mm [kN]": _f(m["F3"], "%.2f"), "F at 6 mm [kN]": _f(m["F6"], "%.2f"),
                     "F at %.1f mm [kN]" % wa[ipk]: _f(m["F99"], "%.2f"), "largest F [kN]": "%.2f at %.1f mm" % (m["peak"], m["w_peak"]),
                     "rms to ATENA's peak [%]": "%.1f" % m["rel"], "first roving rupture [mm]": _f(m["rupt"], "%.1f"),
                     "steps above 5 %": "%d of %d" % (m["nc"], m["n"]), "computed in": hms(W.get("dt_s", np.nan))})
    a.plot(wa, Fa, "-", c="black", lw=1.8, label="ATENA (FLAT_MODULE_005 monitor)")
    a.set_xlabel("deflection of the bottom centre $w$ [mm]"); a.set_ylabel("$F$ [kN]"); a.set_xlim(0, 19); a.set_ylim(bottom=0)
    a.set_title("Module FLAT_MODULE_005; open: steps above the 5 % residual, cross: first roving rupture", fontsize=10)
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, ncol=2)
    b.axhline(1.0, c="black", lw=1.0); b.set_ylim(0.5, 1.5); b.set_xlim(0, 10.5)
    b.set_xlabel("$w$ [mm]"); b.set_ylabel(r"$F/F_{\rm ATENA}$"); b.set_title("against ATENA, to its peak at %.1f mm" % wa[ipk], fontsize=10); b.legend(fontsize=8)
    plt.show()
    show(rows, "Module FLAT_MODULE_005 (largest F: internal force u·f_int/δ, out of equilibrium in a step above 5 %)")
    if cached:
        table()


def table():
    """Every cached run of the study: its material and how it compares with ATENA."""
    rows = []
    for f in sorted(STUDY.glob("m7_*.json")) + sorted(STUDY.glob("c2_*.json")):
        W = json.load(open(f)); mi = W.get("input")
        if mi is None:
            continue
        rows.append((mi, _metrics(W)))
    if not rows:
        return
    A = REF["atena_module"]
    show([{"law": NAME[mi.get("law", "m7")], "E [MPa]": "%.0f" % mi["E"], "f_t [MPa]": "%g" % mi["f_t"], "f_c [MPa]": "%g" % mi["f_c"],
           "G_F [N/mm]": "%g" % mi["G_F"], "E_r [MPa]": "%.0f" % mi["E_r"], "f_ru [MPa]": "%g" % mi["f_ru"], "steps": mi["steps"],
           "scheme": mi.get("solver") or "deck", "F at 3 mm [kN]": _f(m["F3"], "%.2f"), "F at 6 mm [kN]": _f(m["F6"], "%.2f"),
           "F at 9.9 mm [kN]": _f(m["F99"], "%.2f"), "rms [%]": "%.1f" % m["rel"], "first rupture [mm]": _f(m["rupt"], "%.1f")} for mi, m in rows],
         "Cached runs of FLAT_MODULE_005 (outputs/module_study/); ATENA %.2f / %.2f / %.2f kN at 3 / 6 / 9.9 mm"
         % tuple(np.interp(x, A["w_mm"], A["F_kN"]) for x in (3.0, 6.0, 9.943)))


def campaign(mats, steps=30, recalculate=False, procs=4, modules=MODULES):
    """Every module of modules for every material of mats, the runs not cached procs at a time with 10/procs threads
    each, the M7 runs first (logs next to the caches)."""
    todo = [(m, mat) for mat in sorted(mats, key=lambda q: q.get("law", "m7") != "m7") for m in modules
            if recalculate or not cache_path(mat, steps, module=m).exists()]
    if not todo:
        return
    prepare(todo)
    STUDY.mkdir(exist_ok=True)
    nt = str(max(1, 10 // procs))
    env = dict(os.environ, OMP_NUM_THREADS=nt, OPENBLAS_NUM_THREADS=nt, MKL_NUM_THREADS=nt, MPLBACKEND="Agg")
    print("running %d modules, %d at a time ..." % (len(todo), procs), flush=True)
    run_, t0 = [], time.time()
    while todo or run_:
        while todo and len(run_) < procs:
            m, mat = todo.pop(0); out = cache_path(mat, steps, module=m)
            run_.append((m, mat, out, subprocess.Popen(_cmd(mat, steps, None, out, m), cwd=_paths.SOLVER, env=env,
                                                       stdout=open(out.with_suffix(".log"), "w"), stderr=subprocess.STDOUT)))
        time.sleep(10)
        for r in [r for r in run_ if r[3].poll() is not None]:
            run_.remove(r); m, mat, out, pr = r
            if pr.returncode == 0:
                _record(out, mat, steps, None, m)
            print("%s %s: exit %d, %s" % (name(m), NAME[mat.get("law", "m7")], pr.returncode, hms(time.time() - t0)), flush=True)


def band(module):
    """The knots of the fits of the module's mesh (its smallest, mean and largest element band)."""
    import module_calibration as mc
    d = np.load(HERE / setup(module)); return mc.knots(d["nodes"], d["tets"])


def prepare(todo, procs=9):
    """The equivalent constants of the materials at the bands of their modules, in parallel, before the runs."""
    import module_calibration as mc
    mc.prepare([a for m, mat in todo if mat.get("equiv") for a in mc.mesh_args(float(mat["E"]), float(mat["f_t"]), float(mat["f_c"]), float(mat["G_F"]),
                                                                              mat.get("law", "m7"), band(m))], procs)


def _module_metrics(W, module):
    """The rms of the internal force against ATENA up to ATENA's peak over that peak, the first rupture."""
    wa, Fa = atena(module); ipk = int(np.argmax(Fa))
    w, F, Fi, rr, br = _curves(W)
    k = (wa > 0) & (wa <= min(wa[ipk], w.max()))
    return dict(rel=100 * np.sqrt(np.mean((np.interp(wa[k], w, Fi) - Fa[k]) ** 2)) / Fa[ipk],
                ratio=float(np.interp(wa[ipk], w, F) / Fa[ipk]) if w.max() >= wa[ipk] else np.nan,
                rupt=(w[np.argmax(br > 0)] if (br > 0).any() else np.nan), nc=int((rr[1:] > 0.0501).sum()), n=len(rr) - 1)


def _params(module):
    """b and gamma of the module from its deck's name."""
    import re
    name = next(ATENA_DECKS.glob("FLAT_MODULE_run_%03d_*.txt" % (int(module) // 2))).stem
    return dict(zip(("b", "gamma"), map(float, re.search(r"_b([\d.]+)_.*_g([\d.]+)_", name).groups())))


def campaign_plot(mats, steps=30, modules=MODULES):
    """One plot per module: ATENA's monitor and each material (colour: law, dashed: common set); open markers: steps
    above the 5 % residual, cross: the first roving rupture, diamond: the first crushing (failure_study, from the
    snapshots). Then one table per law."""
    from matplotlib.lines import Line2D
    import failure_study as fs
    n = len(modules); nc_ = 3; nr = -(-n // nc_)
    fig, ax = plt.subplots(nr, nc_, figsize=(16, 4.4 * nr), layout="constrained", squeeze=False)
    rows = []
    for a, m in zip(ax.flat, modules):
        wa, Fa = atena(m)
        a.plot(wa, Fa, "-s", ms=3, c="black", lw=2.0)
        for j, mat in enumerate(mats):
            f = cache_path(mat, steps, module=m)
            if not f.exists():
                continue
            W = json.load(open(f)); w, F, _, rr, br = _curves(W); bad = rr > 0.0501; st = style(mat)
            a.plot(w, F, marker="o", ms=2.5, lw=1.5, **st)
            a.plot(w[bad], F[bad], "o", ms=5, mfc="white", mec=st["c"], ls="none")
            if (br > 0).any():
                i = int(np.argmax(br > 0)); a.plot(w[i], F[i], "x", ms=9, mew=2.0, c="#c62828")
            if f.with_name(f.stem + "_snapshots.npz").exists() and fs.history(f, mat)["first_crush"] is not None:
                x = fs.history(f, mat)["first_crush"]; a.plot(x, np.interp(x, w, F), "D", ms=6, c=fs.COL_CRUSH, mec="white")
            rows.append((m, mat, dict(_module_metrics(W, m), dt=W.get("dt_s", np.nan))))
            a.text(0.03, 0.97 - 0.065 * j, "%s %s" % (label(mat), hms(W.get("dt_s", np.nan))), transform=a.transAxes, va="top", fontsize=8, color=st["c"])
        q = _params(m)
        a.set_title("%s · b %g mm, γ %g" % (name(m), q["b"], q["gamma"]), fontsize=10)
        a.set_xlim(0, min(18.5, max(2.0 * wa.max(), 6.0))); a.set_ylim(0, 1.6 * Fa.max())   # the steps past a rupture rise out of equilibrium
        a.set_xlabel("$w$ [mm]"); a.set_ylabel("$F$ [kN]")
    for a in ax.flat[n:]:
        a.axis("off")
    ax.flat[0].legend([Line2D([], [], c="black", marker="s", ms=3)] + [Line2D([], [], **style(q)) for q in mats]
                      + [Line2D([], [], ls="none", marker="o", mfc="white", mec="#757575"), Line2D([], [], ls="none", marker="x", c="#c62828", mew=2),
                         Line2D([], [], ls="none", marker="D", c=fs.COL_CRUSH, mec="white")],
                      ["ATENA"] + [label(q) for q in mats] + ["step above 5 %", "first roving rupture", "first crushing"], fontsize=7.5, loc="lower right")
    plt.show()
    for law in dict.fromkeys(q.get("law", "m7") for q in mats):
        tab = {}
        for m, mat, r in [x for x in rows if x[1].get("law", "m7") == law]:
            q = _params(m); wa, Fa = atena(m); g = mat.get("set") or "run"
            row = tab.setdefault(m, {("module", "run"): "%03d" % (int(m) // 2), ("module", "b [mm]"): "%g" % q["b"], ("module", "γ"): "%g" % q["gamma"],
                                     ("ATENA", "peak [kN] at [mm]"): "%.2f at %.1f" % (Fa.max(), wa[int(np.argmax(Fa))])})
            row.update({(g, "rms [%]"): "%.1f" % r["rel"], (g, "F/F_ATENA at its peak"): _f(r["ratio"], "%.2f"),
                        (g, "first rupture [mm]"): _f(r["rupt"], "%.1f"), (g, "steps above 5 %"): "%d of %d" % (r["nc"], r["n"]), (g, "computed in"): hms(r["dt"])})
        dt = sum(r["dt"] for _, q, r in rows if q.get("law", "m7") == law)
        show(list(tab.values()), "%s against ATENA, own and common input set: rms of the internal force up to ATENA's peak over that peak; the runs sum to %s"
             % (NAME[law], hms(dt)))
