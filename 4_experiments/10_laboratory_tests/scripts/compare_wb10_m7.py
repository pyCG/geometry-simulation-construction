"""WB1.0 with M7 (secant) on the tailored meshes, against the module tests (user, 29 Nov 2026: "run the WB1.0 with the new tet and hex
conforming for the WB1.0 material and the single module and periodic unit, compare both with experiments, using m7 of course").

Runs (simulations/, the WB1.0 material of the M7 comparison, set "WB1.0 ATENA deck"; l_e 40 -> 38.1 mm, one element layer):
  module quarter  Hex27T  m7cmp_wb10q_secant_noedge           TET10T  m7cmp_wb10q_TET10T_secant_noedge (quad plan cut) and
                  m7cmp_wb10q_TET10T_plantri_secant_noedge (the plan in isotropic triangles, 29 Nov 2026)
  unit quarter    Hex27T  m7cmp_wb10u_secant_noedge (conforming, node to node)
                  TET10T  m7cmp_wb10u_TET10T_conf_secant_noedge (conforming, the Hex27 cut with the paired diagonals alike)
Tests: the three WB1.0 module tests FOLD-S-24 (fesolver.curves.references("wb10_module")); the unit was not tested, its curve is
drawn beside the module tests for scale only. Forces of the quarters x 4. Converged steps (residual <= the run's tol) full dots,
the others open; the largest force is taken from the converged steps. Nothing fitted.

    ../../../Parametrization/bin/python compare_wb10_m7.py        (from outputs/wb10_conforming)
writes fig_wb10_m7_fw.png and wb10_m7_compare.json next to this file."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "2_simulation" / "05_nonlinear_solver"   # the solver of stage 05 and its simulations/ (public repository, 29 Nov 2026)
sys.path.insert(0, str(ROOT))
from fesolver.curves import references          # noqa: E402
import matplotlib; matplotlib.use("Agg")        # noqa: E402
import matplotlib.pyplot as plt                 # noqa: E402

SIM = ROOT / "simulations"
RUNS = [("module", "Hex27T", "m7cmp_wb10q_secant_noedge", "#00549f"), ("module", "TET10T (quad plan cut, before)", "m7cmp_wb10q_TET10T_secant_noedge", "#9fc98a"),
        ("module", "TET10T (triangle plan)", "m7cmp_wb10q_TET10T_plantri_secant_noedge", "#57ab27"),
        ("unit", "Hex27T conforming, graded holes", "m7cmp_wb10u_secant_noedge", "#cc071e"),
        ("unit", "TET10T conforming, triangle plan, graded holes", "m7cmp_wb10u_TET10T_conf_secant_noedge", "#f6a800")]


def curve(name):
    m = json.loads((SIM / f"{name}_nl_meta.json").read_text()); c = m["curve"]
    k = float((m["case"].get("symmetry") or {}).get("factor", 1)); tol = float(m["analysis"]["tol"])
    w, F, r = np.asarray(c["w"], float), np.asarray(c["F"], float) * k / 1e3, np.asarray(c["resid"], float)
    return w, F, r <= tol, m


out, fig = {}, None
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
tests = [r for r in references("wb10_module") if r.get("source") == "test"]
for ax, scope in zip(axs, ("module", "unit")):
    for t in tests:
        ax.plot(t["w"], np.asarray(t["F"]) / 1e3, color="0.25", lw=1.0, label=t["label"] if scope == "module" else None)
    for sc, el, name, col in RUNS:
        if sc != scope or not (SIM / f"{name}_nl_meta.json").exists():
            continue
        w, F, ok, m = curve(name)
        ax.plot(np.r_[0, w], np.r_[0, F], color=col, lw=1.2)
        ax.plot(w[ok], F[ok], "o", color=col, ms=4, label=f"FE {el}")
        ax.plot(w[~ok], F[~ok], "o", mfc="white", mec=col, ms=4)
        i = np.where(ok)[0][np.argmax(F[ok])]
        out[name] = dict(scope=scope, element=el, steps=int(len(w)), converged=int(ok.sum()), first_unconverged=float(w[~ok][0]) if (~ok).any() else None,
                         F_1=float(np.interp(1, w, F)), F_4=float(np.interp(4, w, F)), F_max=float(F[i]), w_at_F_max=float(w[i]),
                         seconds=float(m["seconds"]), elements=int(m.get("elements") or 0))
    ax.set_xlabel(r"deflection $w$ [mm]"); ax.set_xlim(0, 15); ax.grid(alpha=0.3)
    ax.set_title("WB1.0 module quarter x 4, M7 against the tests" if scope == "module" else "WB1.0 periodic unit quarter x 4 (not tested; module tests for scale)")
    ax.legend(fontsize=8, loc="upper left")
axs[0].set_ylabel(r"force $F$ [kN]")
fig.tight_layout(); fig.savefig(HERE / "fig_wb10_m7_fw.png", dpi=130)
T = {t["label"]: dict(F_max=float(np.max(t["F"]) / 1e3), w_at_F_max=float(np.asarray(t["w"])[int(np.argmax(t["F"]))]), F_1=float(np.interp(1, t["w"], np.asarray(t["F"]) / 1e3)),
                      F_4=float(np.interp(4, t["w"], np.asarray(t["F"]) / 1e3))) for t in tests}
(HERE / "wb10_m7_compare.json").write_text(json.dumps(dict(runs=out, tests=T), indent=1))
print(json.dumps(dict(runs=out, tests=T), indent=1))
