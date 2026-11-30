"""The report of the element, mesh, solver and run-time study (run_study.py, element_verification/verify_elements.py): figures first,
then the tables, every number read from the JSON files the runs wrote (nothing typed by hand).

    ../../../../Parametrization/bin/python report.py      (from outputs/element_study; writes report.md and fig_*.png)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402
from scipy.optimize import brentq                                  # noqa: E402

HERE = Path(__file__).resolve().parent
EV = HERE.parent / "element_verification" / "element_verification.json"
EL = ("TET10", "Hex20R", "Hex20", "Hex20W", "Hex27")
COL = dict(zip(EL, plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(EL)))))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def hms(s):
    s = int(round(float(s)))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def gci(h, f):
    """Observed order p, Richardson value and fine-grid GCI (Celik et al. 2008, non-uniform ratios) of three levels, finest first."""
    (h1, h2, h3), (f1, f2, f3) = h, f
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    s = np.sign(e32 / e21)
    g = lambda p: p - abs(np.log(abs(e32 / e21)) + np.log((r21 ** p - s) / (r32 ** p - s))) / np.log(r21)   # noqa: E731
    try:
        p = brentq(g, 0.05, 20)
    except ValueError:
        p = float("nan")
    fx = (r21 ** p * f1 - f2) / (r21 ** p - 1)
    return p, fx, 1.25 * abs(e21 / f1) / (r21 ** p - 1)


def linear():
    d = json.loads((HERE / "linear.json").read_text())
    rows = {}
    for el in EL:
        L = sorted((v for v in d.values() if v.get("element") == el and "k" in v), key=lambda v: -v["l_e"])
        if len(L) < 3:
            continue
        h = [v["l_e"] for v in L]; k = [v["k"] / 1e3 for v in L]
        p, kx, G = gci(h[-1:-4:-1], k[-1:-4:-1])
        rows[el] = dict(L=L, h=h, k=k, p=p, k_ext=kx, gci=G)
    ref = float(np.mean([rows[e]["k_ext"] for e in ("Hex20", "Hex27") if e in rows]))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for el, r in rows.items():
        n = [v["dofs"] for v in r["L"]]; err = [100 * abs(x - ref) / ref for x in r["k"]]
        ax[0].plot(r["h"], r["k"], "o-", color=COL[el], label=el, ms=4)
        ax[1].loglog(n, err, "o-", color=COL[el], label=el, ms=4)
        tt = [sum(v["times"][q] for q in ("mesh", "assembly", "constraints", "factor", "solve")) for v in r["L"]]
        ax[2].loglog(n, tt, "o-", color=COL[el], label=el, ms=4)
    ax[0].axhline(ref, color="0.5", ls="--", lw=0.8); ax[0].invert_xaxis()
    ax[0].set_xlabel(r"element size $l_e$ [mm]"); ax[0].set_ylabel(r"stiffness $k = F/w$ [kN/mm]")
    ax[1].set_xlabel("unknowns"); ax[1].set_ylabel(r"$|k - k_\infty| / k_\infty$ [%]")
    ax[2].set_xlabel("unknowns"); ax[2].set_ylabel("mesh + assembly + solve [s]")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / "fig_linear_convergence.png", dpi=200); plt.close(fig)
    out = ["## Linear elastic convergence (WB1.0 module quarter, w = 1 mm on the web top and ridge, quarter x 4)", "",
           "![](fig_linear_convergence.png)", "",
           f"Reference $k_\\infty$ = {ref:.4f} kN/mm: the mean of the Richardson values of Hex20 (3x3x3) and Hex27 (the fully integrated "
           "elements). Two layers through the thickness at every size: the refinement is in plan, the limit is that of two layers.", "",
           "| element | l_e [mm] | unknowns | k [kN/mm] | error | mesh | assembly | factor | solve |", "|---|---|---|---|---|---|---|---|---|"]
    for el, r in rows.items():
        for v in r["L"]:
            t = v["times"]
            out.append(f"| {el} | {v['l_e']:g} | {v['dofs']} | {v['k'] / 1e3:.4f} | {100 * abs(v['k'] / 1e3 - ref) / ref:.2f} % | {t['mesh']:.2f} s | "
                       f"{t['assembly']:.2f} s | {t['factor']:.2f} s | {t['solve']:.3f} s |")
    out += ["", "| element | observed order (3 finest) | Richardson k [kN/mm] | GCI fine | quality: scaled Jacobian min / mean (l_e 20) | "
            "smallest eigenvalues / largest (l_e 40) |", "|---|---|---|---|---|---|"]
    for el, r in rows.items():
        q = next(v["quality"] for v in r["L"] if v["l_e"] == 20.0)
        eig = next((v["eig"]["ratio"] for v in r["L"] if "eig" in v), [])
        qs = (f"{q.get('tet_sj_min', float('nan')):.3f} / {q.get('tet_sj_mean', float('nan')):.3f} (tets)" if el == "TET10"
              else f"{q.get('sj_min', float('nan')):.3f} / {q.get('sj_mean', float('nan')):.3f}")
        out.append(f"| {el} | {r['p']:.2f} | {r['k_ext']:.4f} | {100 * r['gci']:.2f} % | {qs} | " + ", ".join(f"{x:.1e}" for x in eig[:4]) + " |")
    return out


def solvers():
    f = HERE / "solvers.json"
    if not f.exists():
        return []
    d = json.loads(f.read_text())
    names = list(next(iter(d.values()))["solvers"])
    out = ["## Linear solvers (reduced system of the module quarter, l_e 20 mm, M1 CPU)", "",
           "| solver | " + " | ".join(f"{el} ({d[el]['retained']})" for el in d) + " |", "|---|" + "---|" * len(d)]
    for n in names:
        cells = []
        for el in d:
            v = d[el]["solvers"][n]
            cells.append(f"{v['seconds']:.2f} s, {v['residual']:.0e}" + (f", {v['iterations']} it" if "iterations" in v else "") if "seconds" in v else "failed")
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    return out


def verification():
    if not EV.exists():
        return []
    d = json.loads(EV.read_text())
    return ["## Element verification", "", "The patch tests, zero-energy modes, Jacobians and the cantilever of every element: "
            "outputs/element_verification/element_verification.md (verify_elements.py, " + str(d.get("meta", {}).get("date", "")) + ")."]


def nonlinear():
    f = HERE / "nonlinear.json"
    if not f.exists():
        return []
    d = {k: v for k, v in json.loads(f.read_text()).items() if "F_max" in v}
    if not d:
        return []
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for law, a in zip(("c2", "m7"), ax):
        for el in EL:
            pts = sorted((v["l_e"], v["F_max"]) for v in d.values() if v["element"] == el and v["law"] == law and v.get("F_max"))
            if pts:
                a.plot(*zip(*pts), "o-", color=COL[el], label=el, ms=4)
        a.set_title({"c2": "Cementitious2", "m7": "M7"}[law]); a.set_xlabel(r"$l_e$ [mm]"); a.set_ylabel(r"$F_\max$ (in equilibrium) [kN]")
        a.invert_xaxis()
    ax[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(HERE / "fig_nonlinear_mesh.png", dpi=200); plt.close(fig)
    out = ["## Nonlinear mesh study (module quarter, hinged plates, push-only beam, R6 solver)", "", "![](fig_nonlinear_mesh.png)", "",
           "| run | unknowns | steps in equilibrium | F_max [kN] | at w [mm] | Newton iterations | s / iteration | set-up | run |",
           "|---|---|---|---|---|---|---|---|---|"]
    sim = HERE.parents[1] / "simulations"
    for k, v in sorted(d.items()):
        m = json.loads((sim / f"{k}_nl_meta.json").read_text())
        it = int(sum(m["curve"].get("iters", [])))
        solve = float(m.get("seconds", 0)) - float(m.get("setup_seconds", 0)) - float(m.get("record_seconds", 0)) - float(m.get("hook_seconds", 0))
        out.append(f"| {k} | {v.get('dofs')} | {v['converged']} / {v['steps']} | {v['F_max']:.2f} | {v['w_at_F_max']} | {it} | "
                   f"{solve / max(it, 1):.2f} | {hms(v.get('setup') or 0)} | {hms(v.get('seconds') or 0)} |")
    return out


def strategies():
    """The nonlinear strategies of the convergence study of 25 Nov 2026 (v10 module, M7, Hex20R): steps in equilibrium and time."""
    sim = HERE.parents[1] / "simulations"
    rows = []
    for f in sorted(sim.glob("convstudy_wb10_module_R*_nl_meta.json")):
        m = json.loads(f.read_text()); c = m["curve"]; tol = float(m["analysis"].get("tol", 0.05))
        ok = [i for i, r in enumerate(c["resid"]) if r <= tol + 1e-12]
        rows.append(f"| {f.name.split('module_')[1][:-13]} | {m['analysis'].get('solver')} | {tol:g} | {len(ok)} / {len(c['F'])} | "
                    f"{max(c['F'][i] for i in ok) / 1e3:.2f} | {int(sum(c.get('iters', [])))} | {hms(m.get('seconds', 0))} |")
    if not rows:
        return []
    return ["## Nonlinear strategies (convergence study, WB1.0 module, M7, Hex20R l_e 20, 25 Nov 2026)", "",
            "| run | options | tol | steps in equilibrium | F_max [kN] | iterations | time |", "|---|---|---|---|---|---|---|"] + rows


if __name__ == "__main__":
    md = ["# Element, mesh, solver and run-time study, WB1.0 module quarter (M1 CPU)", ""]
    for part in (linear, solvers, nonlinear, strategies, verification):
        md += part() + [""]
    (HERE / "report.md").write_text("\n".join(md))
    print("report.md written")
