"""The M7 module-quarter pair (secant matrix, consistent tangent) against the WB1.0 module tests (user, 29 Nov 2026: "after the run,
compare it with the experimental results of the wb1.0 module, for secant and tangent m7"). Validation only: nothing is fitted to the
tests (no material constant, no tolerance, no step changed to approach them).

References: fesolver.curves.references("wb10_module"): the experiments WB1, WB2, WB3 (FOLD-S-24) and, as context, ATENA and the earlier
Cem2/M7 runs on the ATENA mesh. The runs are quarters: F x case.symmetry.factor (4). Per curve: F at w 1, 2, 4, 5.6, 8, 10, 12 mm
(interpolated; a run between its converged steps, up to its last converged step), the peak force and its w (a run: the largest converged step), the initial
stiffness (F / w at the first point; the tests: the secant at w 0.5 mm), the converged range. Full dots: converged steps (residual <=
tol), open dots: the others.

    ../../Parametrization/bin/python outputs/sensitivity/m7_vs_tests.py [run ...]   # -> outputs/sensitivity/m7_vs_tests.png / .json
    ../../Parametrization/bin/python outputs/sensitivity/m7_vs_tests.py --unit       # periodic unit pair -> m7_vs_tests_unit.png / .json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "2_simulation" / "05_nonlinear_solver"   # the solver of stage 05 and its simulations/ (public repository, 29 Nov 2026)
sys.path.insert(0, str(ROOT))
RUNS = ["m7cmp_wb10q_secant", "m7cmp_wb10q_consistent"]
# periodic unit quarter: conforming mesh, interface layer, bolts; the regularised pair (K_nn,min = 1e-3 K_nn on the open rows,
# user, 29 Nov 2026: "you need to regularize, like in atena") and the secant run without it
RUNS_UNIT = ["m7cmp_wb10u_secant", "m7cmp_wb10u_secant_kmin", "m7cmp_wb10u_consistent_kmin"]
W_AT = [1.0, 2.0, 4.0, 5.6, 8.0, 10.0, 12.0]


def run_curve(name):
    m = json.loads((ROOT / "simulations" / f"{name}_nl_meta.json").read_text())
    c = m["curve"]; f = float((m.get("case") or {}).get("symmetry", {}).get("factor", 1.0))
    tol = float((m.get("case") or {}).get("analysis", {}).get("tol", 0.05))
    w = np.abs(np.asarray(c["w"], float)); F = f * np.asarray(c["F"], float) / 1e3
    conv = np.asarray(c["resid"], float) <= tol
    return dict(name=name, w=w, F=F, conv=conv, tol=tol, seconds=float(m.get("seconds", np.nan)), iters=list(map(int, c["iters"])),
                resid=list(map(float, c["resid"])), stop=m.get("stop_reason"))


def at(w, F, x, upto=None):
    if upto is not None and x > upto + 1e-9:
        return None
    if x < w.min() - 1e-9 or x > w.max() + 1e-9:
        return None
    return float(np.interp(x, w, F))


def summary_run(r):
    cw, cF = r["w"][r["conv"]], r["F"][r["conv"]]
    # the converged range: from the start up to the last step before the first unconverged one, and every converged step
    first_bad = int(np.argmin(r["conv"])) if (~r["conv"]).any() else len(r["conv"])
    upto = float(r["w"][first_bad - 1]) if first_bad > 0 else 0.0
    k = int(np.argmax(cF)) if len(cF) else None
    return dict(F_at={str(x): at(cw, cF, x) if len(cw) > 1 else None for x in W_AT},        # interpolated between converged steps
                first_unconverged_w=float(r["w"][first_bad]) if first_bad < len(r["conv"]) else None,
                unconverged_w=[float(x) for x in r["w"][~r["conv"]]],
                F_peak=float(cF[k]) if k is not None else None, w_peak=float(cw[k]) if k is not None else None,
                k0=float(r["F"][0] / r["w"][0]), converged_steps=int(r["conv"].sum()), steps=len(r["conv"]),
                converged_up_to_w=upto, last_converged_w=float(cw.max()) if len(cw) else None, seconds=r["seconds"],
                iterations=int(sum(r["iters"])), tol=r["tol"])


def summary_ref(w, F):
    w = np.asarray(w, float); F = np.asarray(F, float) / 1e3
    k = int(np.argmax(F))
    return dict(F_at={str(x): at(w, F, x) for x in W_AT}, F_peak=float(F[k]), w_peak=float(w[k]), k0=at(w, F, 0.5) / 0.5 if at(w, F, 0.5) else None,
                w_max=float(w.max()))


def main(names, tag=""):
    from fesolver.curves import references
    refs = references("wb10_module")
    out = dict(note="validation only: nothing fitted to the tests; forces of the quarter x 4, kN; w mm", runs={}, references={})
    runs = [run_curve(n) for n in names if (ROOT / "simulations" / f"{n}_nl_meta.json").exists()]
    for r in runs:
        out["runs"][r["name"]] = summary_run(r)
    for q in refs:
        if q.get("w"):
            out["references"][q["label"]] = summary_ref(q["w"], q["F"])
    (HERE / f"m7_vs_tests{tag}.json").write_text(json.dumps(out, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    grey = ["0.35", "0.55", "0.75"]
    for i, q in enumerate([q for q in refs if q.get("source") == "test"]):
        ax.plot(q["w"], np.asarray(q["F"]) / 1e3, color=grey[i % 3], lw=1.6, label=q["label"])
    for q in refs:
        if q.get("source") in ("atena", "deckrun"):
            ax.plot(q["w"], np.asarray(q["F"]) / 1e3, color="0.6", lw=0.8, ls=":", label=q["label"])
    for r in runs:
        base = r["name"].removesuffix("_kmin"); kmin = r["name"].endswith("_kmin")
        c = "#d95f02" if base.endswith("secant") else "#1b9e77"
        lab = ("M7, secant matrix" if base.endswith("secant") else "M7, consistent tangent") + (", K_min" if kmin else "") + f" (tol {100 * r['tol']:g} %)"
        ls = "-" if (kmin or tag != "_unit") else "--"
        ax.plot(r["w"], r["F"], color=c, lw=1.2, ls=ls, label=lab)
        ax.plot(r["w"][r["conv"]], r["F"][r["conv"]], "o", color=c, ms=4)
        ax.plot(r["w"][~r["conv"]], r["F"][~r["conv"]], "o", mfc="white", mec=c, ms=4)
    ax.set_xlabel("deflection w [mm]"); ax.set_ylabel("force F [kN]")
    what = "WB1.0 periodic unit quarter (x 4)" if tag == "_unit" else "WB1.0 module"
    ax.set_title(f"{what}: M7 secant vs consistent tangent\nagainst the module tests (no fit)", fontsize=10)
    ax.set_xlim(left=0); ax.set_ylim(bottom=0); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="best")
    fig.tight_layout(); fig.savefig(HERE / f"m7_vs_tests{tag}.png", dpi=160)
    print(json.dumps(out, indent=1)[:4000])


if __name__ == "__main__":
    if sys.argv[1:] == ["--unit"]:
        main(RUNS_UNIT, "_unit")
    else:
        main(sys.argv[1:] or RUNS)
