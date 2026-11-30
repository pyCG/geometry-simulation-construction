"""
slab_section_validation - the mid-span M-kappa against what was measured or computed, with nothing fitted

    flat coupon, LC3            M_R of the bending tests, the section tool on its home ground
    FLAT_MODULE 74 ATENA runs   M = F L / 4 of the campaign, its deck material; only the runs that reached all their
                                steps show a capacity, the others stopped on a non-converged step

Output: output/Slab_Comparison/section_validation.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slab_section as ss  # noqa: E402

OUTPUT_DIR = os.path.join(HERE, "..", "output", "Slab_Comparison")
FULL_RUN_STEPS = 29

def flat_module_runs():
    import pandas as pd
    d = pd.read_excel(os.path.join(HERE, "..", "input", "Auswertung.xlsx"))
    rows = []
    for _, r in d.iterrows():
        design = dict(a=r["a [mm]"], b=r["b [mm]"], c=r["c [mm]"], e_x=r["ex [mm]"], e_y=r["ey [mm]"], gamma=r["g [rad]"], h=r["t [mm]"])
        mk = ss.folded(design, m=ss.DECK).moment_curvature(ss.DECK)
        rows.append(dict(run=r["Modul"], M_section=mk["M_R"] * 1e-6, M_first=mk["first"][2] * 1e-6 if mk["first"] else None,
                         first=mk["first"][0] if mk["first"] else None, M_atena=float(r["Biegetragfaehigkeit [kNm]"]),
                         F_atena=float(r["F_max [kN]"]), steps=int(r["Lastschritte"]), a=float(r["a [mm]"]), b=float(r["b [mm]"]), g=float(r["g [rad]"])))
    return rows


def run():
    out = {}
    c = ss.rectangle(100.0, 15.0, 7.5, 7 * ss.LC3["A_warp"]).moment_curvature(ss.LC3)
    out["coupon"] = dict(M_section_Nm=c["M_R"] * 1e-3, M_test_Nm=102.0, first=c["first"][0])
    rows = flat_module_runs()
    full = [x for x in rows if x["steps"] >= FULL_RUN_STEPS]
    r = np.array([x["M_section"] / x["M_atena"] for x in full])
    out["flat_module"] = dict(n=len(rows), n_full=len(full), ratio_mean=float(r.mean()), ratio_min=float(r.min()), ratio_max=float(r.max()), rows=rows)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "section_validation.json"), "w", encoding="utf8") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


if __name__ == "__main__":
    o = run()
    print("coupon", o["coupon"])
    print({k: v for k, v in o["flat_module"].items() if k != "rows"})
