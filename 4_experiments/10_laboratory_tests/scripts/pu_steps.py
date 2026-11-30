"""The steps of the notebook notebooks/pu_study.ipynb: the WB1.0 module, the periodic unit and the 2 x 2 quarter, run on one GPU of
MIT Engaging (outputs/pu_study/make_steps.py), read back from simulations/pu_study_runs (sync_engaging.sh down).

Every function does one step and the notebook calls them one per cell. The curves are the runs' own (no tuning): the force of the
beam F against the imposed beam displacement w, the quarter times 4 (its symmetry factor) and, where it is compared with the tests
WB_1, WB_2, plus G = 2.76 kN (the self weight and the load transfer structure the test's load cells carried, 09_Experimental).

The link between the three models is the beam at midspan (no fit): the moment per width m = F L / (4 b) against
    kappa = 12 w / L^2        the curvature at midspan of an elastic simply supported beam under a point load (w = F L^3 / (48 E I))
    theta = 4 w / L           the rotation of each half when the beam turns about one hinge at midspan (a cracked midspan)
with L the span between the support lines and b the width the beam loads.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "2_simulation" / "05_nonlinear_solver"   # the solver of stage 05 and its simulations/ (public repository, 29 Nov 2026)
RUNS = ROOT / "simulations" / "pu_study_runs"
FIGS = HERE / "figures"
G_TEST = 2760.0                                                   # N, the self weight + load transfer structure of WB_1, WB_2

LAWS = {"Cem2": "Cementitious2", "M7": "M7"}
#: key: (case prefix, label, span L [mm], loaded width b [mm], test group)
MODELS = {
    "module": ("WB1.0_module_hinge_push", "module", 572.8, 963.5, "wb10_module"),
    "unit": ("WB1.0_unit_hinge_interface_push", "periodic unit", 572.8, 1019.3, None),
    "quarter": ("WB1.0_assembly_quarter_nopad_hinge_interface_push", "2 x 2 assembly (quarter x 4)", 1500.0, 2 * 1019.3, "wb10_assembly"),
}
COLOURS = {"module": "#440154", "unit": "#21918c", "quarter": "#e3a008"}
COMBOS = {"P3": "D1 + rovings on the GPU (fastest)", "D1": "direct cuDSS, assembled, fp64", "D2": "direct cuDSS, mixed precision",
          "K01": "PCG + stale factor, assembled", "K03": "PCG + stale factor, matrix-free", "P1": "D1, phase profile", "P2": "D1, law on the CPU",
          "D1w": "D1 again, warm node", "P3w": "P3 again, warm node"}


def hms(s):
    """Seconds as 0h00m00s (the convention of every computed result)."""
    s = int(round(float(s)))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def run_name(model, law, gpu="H100", cid="P3"):
    return f"{MODELS[model][0]}_{law}_{gpu}_{cid}"


def meta(name):
    """The meta of a run (None while it is not back)."""
    f = RUNS / name / f"{name}_nl_meta.json"
    if not f.exists():
        return None
    return json.loads(f.read_text())


def best_run(model, law, gpu="H100"):
    """The run of a model: P3, else D1 (batch A falls back to D1 when P3 does not get through)."""
    for cid in ("P3", "D1"):
        m = meta(run_name(model, law, gpu, cid))
        if m is not None and m.get("curve", {}).get("F"):
            return run_name(model, law, gpu, cid), m
    return None, None


def curve(m, with_ok=False):
    """w [mm], F [N] of the steps of a run from (0, 0), the quarter times its factor, and (with_ok) which steps are in equilibrium: the
    relative residual within the run's own tolerance (analysis.tol). The convention of every F-w curve (user, 25 Nov 2026): a full dot
    where a step converged, an open dot where not; the non-converged steps stay, except a streak of 8 or more without equilibrium
    (the failure, fesolver.curves.trim at the run's tolerance); the peak is taken over the converged steps only."""
    from fesolver.curves import trim
    c = m["curve"]
    tol = float(m.get("analysis", {}).get("tol", 0.05))
    k = float((m.get("case", {}).get("symmetry") or {}).get("factor", 1))
    rec = trim(dict(w=list(c["w"]), F=list(c["F"]), resid=list(c["resid"])), lim=1.0001 * tol)
    w = np.array([0.0] + [float(x) for x in rec["w"]])
    F = np.array([0.0] + [k * float(x) for x in rec["F"]])
    ok = np.array([True] + [float(r) <= 1.0001 * tol for r in rec["resid"]])
    return (w, F, ok) if with_ok else (w, F)


def peak(m):
    """(F_max [N], w at F_max [mm], last converged w [mm]) over the converged steps."""
    w, F, ok = curve(m, with_ok=True)
    i = int(np.argmax(np.where(ok, F, -np.inf)))
    return float(F[i]), float(w[i]), float(w[ok][-1])


def plot_steps(ax, w, F, ok, scale=1.0, add=0.0, **kw):
    """A curve with its steps marked: full dots in equilibrium, open dots without."""
    line, = ax.plot(w, (F + add) / scale, **kw)
    c = line.get_color()
    ax.plot(w[ok], (F[ok] + add) / scale, "o", ms=2.2, color=c, mec=c)
    ax.plot(w[~ok], (F[~ok] + add) / scale, "o", ms=2.2, mfc="white", mec=c, mew=0.6)
    return line


def tests(group):
    """The tests of a group as (label, w [mm], F [N]) (fesolver.curves.references: FOLD-S-24; WB_1, WB_2 with G)."""
    from fesolver.curves import references
    out = []
    for r in references(group):
        if r["source"] == "test":
            out.append((r["label"], np.asarray(r["w"], float), np.asarray(r["F"], float)))
    return out


def log_text(name):
    f = RUNS / name / "log.txt"
    return f.read_text(errors="replace") if f.exists() else ""


def device_phases(name):
    """The seconds per phase of the device path from the run's 'device:' line (strains, law, assemble, factor, solve, ...)."""
    out = {}
    for line in log_text(name).splitlines():
        if line.strip().startswith("device:"):
            for k, v in re.findall(r"([a-z_]+) ([0-9.]+)", line):
                out[k] = float(v)
    return out


def complexity(m, name):
    """The size of a model: elements, nodes, dofs, Gauss points, roving pieces, bolts, interface pairs, one-sided rows, steps."""
    text = log_text(name)
    uni = re.search(r"(\d+) unilateral nodes", text)
    pairs = re.search(r"interface elements: (\d+) node pairs", text)
    it = m["curve"].get("iters") or []
    return dict(elements=m.get("tets"), nodes=m.get("nodes"), dofs=m.get("dofs"), gauss=4 * int(m.get("tets") or 0),
                rovings=m.get("pieces"), bolts=len(m.get("bolts") or []), interface_pairs=int(pairs.group(1)) if pairs else 0,
                unilateral=int(uni.group(1)) if uni else 0, steps=len(m["curve"]["F"]), newton=int(sum(it)))


def solve_seconds(m):
    return float(m["seconds"]) - float(m.get("record_seconds", 0.0))


# --------------------------------------------------------------------------------------------- tables
def table_models(gpu="H100"):
    """One row per model and law: the run, its size, its time, its peak."""
    rows = []
    for law in LAWS:
        for key in MODELS:
            name, m = best_run(key, law, gpu)
            if m is None:
                rows.append(dict(model=MODELS[key][1], law=law, run="not back yet"))
                continue
            Fp, wp, wl = peak(m)
            ok = curve(m, with_ok=True)[2]
            r = dict(model=MODELS[key][1], law=law, run=name.split("_")[-1], **complexity(m, name), converged=f"{int(ok.sum()) - 1}/{len(ok) - 1}",
                     time=hms(solve_seconds(m)), s_per_newton=round(solve_seconds(m) / max(1, complexity(m, name)["newton"]), 3),
                     F_max_kN=round(Fp / 1e3, 2), w_at_F_max=round(wp, 2), w_last_converged=round(wl, 2))
            rows.append(r)
    return rows


def table_combos(gpu="H100"):
    """The solver combinations of batch C per model and law: time, iterations, peak, max force difference to D1."""
    rows = []
    for law in LAWS:
        for key in MODELS:
            ref = meta(run_name(key, law, gpu, "D1w")) or meta(run_name(key, law, gpu, "D1"))      # the warm D1 when it is there
            Fr = curve(ref)[1] if ref else None
            for cid in COMBOS:
                name = run_name(key, law, gpu, cid)
                m = meta(name)
                done = RUNS / name / "done.txt"
                if m is None or not m.get("curve", {}).get("F"):
                    st = "not run" if not done.exists() else "failed: " + (re.findall(r"(LinearSolveFailed[^\n]*|Error[^\n]*)", log_text(name)) or ["see log"])[-1][:90]
                    rows.append(dict(model=MODELS[key][1], law=law, id=cid, combination=COMBOS[cid], status=st))
                    continue
                w, F = curve(m)
                d = None
                if Fr is not None:
                    k = min(len(F), len(Fr))
                    d = float(np.max(np.abs(F[1:k] - Fr[1:k]) / np.maximum(np.abs(Fr[1:k]), 1.0))) if k > 1 else None
                t = solve_seconds(m)
                t1 = solve_seconds(ref) if ref else None
                rows.append(dict(model=MODELS[key][1], law=law, id=cid, combination=COMBOS[cid], status="ok" if m.get("done") else "stopped",
                                 time=hms(t), x_vs_D1=(f"{t1 / t:.2f}x" if t1 else ""), newton=int(sum(m["curve"].get("iters") or [])),
                                 max_dF_vs_D1=(f"{100 * d:.2g} %" if d is not None else ""), F_max_kN=round(peak(m)[0] / 1e3, 2)))
    return rows


# --------------------------------------------------------------------------------------------- figures
def style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                         "legend.frameon": False, "legend.fontsize": 7, "xtick.direction": "in", "ytick.direction": "in", "savefig.bbox": "tight"})


def fig_fw(gpu="H100", save=True):
    """F-w of the three models per law, each beside its tests: the module with FOLD-S-24, the 2 x 2 with WB_1, WB_2 (F + G), the
    periodic unit alone (no test)."""
    import matplotlib.pyplot as plt
    style()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for ax, key in zip(axes, MODELS):
        prefix, label, L, b, group = MODELS[key]
        for law, ls in (("Cem2", "-"), ("M7", "--")):
            name, m = best_run(key, law, gpu)
            if m is None:
                continue
            w, F, ok = curve(m, with_ok=True)
            add = G_TEST if key == "quarter" else 0.0
            plot_steps(ax, w, F, ok, 1e3, add, ls=ls, color=COLOURS[key], label=f"FE, {law}" + (" (+ $G$)" if add else ""))
        for k, (lab, w, F) in enumerate(tests(group) if group else []):
            ax.plot(w, F / 1e3, color="0.45", lw=0.7, ls=(0, (1, 1.2)) if k else "-", label=lab.split(" (")[0].replace("experiment ", "test "))
        ax.set_title(label)
        ax.set_xlabel("$w$ [mm]")
        ax.set_xlim(0, 40 if key == "quarter" else 20)
        ax.set_ylim(bottom=0)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("$F$ [kN]")
    fig.tight_layout()
    if save:
        FIGS.mkdir(exist_ok=True)
        fig.savefig(FIGS / "pu_fw.pdf")
    return fig


def normalised(key, law, gpu="H100"):
    """m [N mm/mm], kappa [1/mm], theta [-] of a model's run (the beam at midspan, see the module docstring)."""
    name, m = best_run(key, law, gpu)
    if m is None:
        return None
    w, F = curve(m)
    L, b = MODELS[key][2], MODELS[key][3]
    return dict(m=F * L / (4 * b), kappa=12 * w / L ** 2, theta=4 * w / L)


def fig_normalised(gpu="H100", save=True):
    """m against kappa (elastic beam) and against theta (hinge at midspan), the three models on one plot per law."""
    import matplotlib.pyplot as plt
    style()
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 4.2))
    for j, law in enumerate(LAWS):
        for key in MODELS:
            r = normalised(key, law, gpu)
            if r is None:
                continue
            axes[0, j].plot(1e6 * r["kappa"], r["m"] / 1e3, color=COLOURS[key], label=MODELS[key][1])
            axes[1, j].plot(1e3 * r["theta"], r["m"] / 1e3, color=COLOURS[key], label=MODELS[key][1])
        axes[0, j].set_title(LAWS[law])
        axes[0, j].set_xlabel(r"$\kappa = 12\,w/L^2$ [$10^{-6}$/mm]")
        axes[1, j].set_xlabel(r"$\theta = 4\,w/L$ [mrad]")
        for i in range(2):
            axes[i, j].set_ylabel(r"$m = F L/(4 b)$ [kN mm/mm]")
            axes[i, j].set_xlim(left=0); axes[i, j].set_ylim(bottom=0)
        axes[0, j].legend(loc="lower right")
    fig.tight_layout()
    if save:
        FIGS.mkdir(exist_ok=True)
        fig.savefig(FIGS / "pu_normalised.pdf")
    return fig


def predict_assembly(src, law, how, gpu="H100"):
    """The F-w of the 2 x 2 assembly predicted from a cheaper model (src "unit" or "module"): its m at the same kappa (how
    "kappa") or the same theta (how "theta"), F = 4 b m / L and w from kappa or theta with L, b of the 2 x 2."""
    r = normalised(src, law, gpu)
    if r is None:
        return None
    L, b = MODELS["quarter"][2], MODELS["quarter"][3]
    F = 4 * b * r["m"] / L
    w = r["kappa"] * L ** 2 / 12 if how == "kappa" else r["theta"] * L / 4
    return w, F


def fig_prediction(gpu="H100", save=True):
    """The 2 x 2 assembly: its own FE run, the tests WB_1, WB_2, and the curves predicted from the periodic unit and from the
    module by the two beam links (kappa, theta), all plus G."""
    import matplotlib.pyplot as plt
    style()
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4), sharey=True)
    for ax, law in zip(axes, LAWS):
        name, m = best_run("quarter", law, gpu)
        if m is not None:
            w, F, ok = curve(m, with_ok=True)
            plot_steps(ax, w, F, ok, 1e3, G_TEST, color=COLOURS["quarter"], label="2 x 2, FE (quarter x 4)")
        for src in ("unit", "module"):
            for how, ls in (("kappa", "-"), ("theta", "--")):
                p = predict_assembly(src, law, how, gpu)
                if p is None:
                    continue
                ax.plot(p[0], (p[1] + G_TEST) / 1e3, ls, color=COLOURS[src], lw=0.8, label=f"from the {MODELS[src][1]}, same {'$\\kappa$' if how == 'kappa' else '$\\theta$'}")
        for k, (lab, w, F) in enumerate(tests("wb10_assembly")):
            ax.plot(w, F / 1e3, color="0.45", lw=0.7, ls=(0, (1, 1.2)) if k else "-", label=lab.split(" (")[0].replace("experiment ", "test "))
        ax.set_title(LAWS[law]); ax.set_xlabel("$w$ [mm]"); ax.set_xlim(0, 40); ax.set_ylim(bottom=0)
    axes[0].set_ylabel("$F + G$ [kN]")
    axes[1].legend(loc="lower right", fontsize=6)
    fig.tight_layout()
    if save:
        FIGS.mkdir(exist_ok=True)
        fig.savefig(FIGS / "pu_prediction.pdf")
    return fig


PHASES = ("strains", "law", "assemble", "tangent", "factor", "solve", "other")


def fig_phases(gpu="H100", save=True):
    """The wall time of each model's run split into the phases of the device path (its 'device:' line), per law: where the time of
    the GPU run goes as the model grows from the module to the 2 x 2."""
    import matplotlib.pyplot as plt
    style()
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, law in zip(axes, LAWS):
        labels = []
        for i, key in enumerate(MODELS):
            name, m = best_run(key, law, gpu)
            labels.append(MODELS[key][1].split(" (")[0])
            if m is None:
                continue
            ph = device_phases(name)
            left = 0.0
            for k, p in enumerate(PHASES):
                v = ph.get(p, 0.0)
                ax.barh(i, v, left=left, color=cmap(k / (len(PHASES) - 1) * 0.88), label=p if i == 0 else None)
                left += v
        ax.set_yticks(range(len(MODELS)), labels)
        ax.set_title(LAWS[law]); ax.set_xlabel("seconds of the device path")
    axes[0].legend(loc="lower right", fontsize=6)
    fig.tight_layout()
    if save:
        FIGS.mkdir(exist_ok=True)
        fig.savefig(FIGS / "pu_phases.pdf")
    return fig
