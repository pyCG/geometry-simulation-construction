"""
Robustness of the formwork rules over the module parameters: one parameter at a time at fractions of its valid
range (constraints.valid_ranges, the others held at the values of the preset), each design built and checked
(demould_check, overlap_check, closure_check, the parts on the bed).  The cuts are automatic for every design but
the preset itself, which keeps its own.  Results in outputs/formwork/sweep.json, one row per design, written after
each design.

    python formwork_sweep.py                       every parameter, preset WB2.0
    python formwork_sweep.py a gamma               only these parameters
    python formwork_sweep.py --preset WB1.0 --fractions 0.1,0.9
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import formwork as fw
import formwork_steps as st
from waterbomb.symmetric import module_page
from waterbomb.symmetric.constraints import valid_ranges

KEYS = ["a", "b", "c", "gamma", "e_x", "e_y", "h"]


def designs(preset="WB2.0", keys=KEYS, fractions=(0.08, 0.3, 0.7, 0.92)):
    """[(name, module inputs, cuts kept)] of the sweep: the preset with its bolt spacing on the sliders (no bolt
    layout per bolt, which belongs to one geometry), then each parameter at each fraction of its valid range."""
    base = dict(module_page.inputs(st.presets()[preset]))
    base["bolt_config"] = ""
    params = dict({k: base[k] for k in KEYS + ["d_b", "e_b", "d1", "d2"]}, bolt_config=None, l_x=base["l_x"],
                  l_y=base["l_y"], c_reinf=base["c_reinf"], layers=[base["z_m"]])
    ranges = valid_ranges(params, KEYS, pocket=False)
    out = [(preset, base, True)]
    for k in keys:
        lo, hi = ranges[k]
        for f in fractions:
            out.append((f"{k}={lo + f * (hi - lo):.4g}", dict(base, **{k: float(lo + f * (hi - lo))}), False))
    return out, {k: [float(a), float(b)] for k, (a, b) in ranges.items()}


def check(inputs, keep_cuts):
    """One row: build time, the checks, the parts that do not fit the bed, the cuts and the notes."""
    t0 = time.time()
    wb, stage = st.module_of(inputs)
    F = fw.build(wb, fw.FormworkDesign(cast=stage) if keep_cuts else
                 fw.FormworkDesign(cast=stage, cuts_x=None, cuts_y=None))
    r = dict(build_s=round(time.time() - t0, 1))
    dm = fw.demould_check(F)
    ov = [x for x in fw.overlap_check(F) if x["overlap [mm3]"] > 1.0]
    cl = fw.closure_check(F)
    P = fw.part_table(F)
    r.update(free=all(x["free"] for x in dm), blocked=[x["moves"] for x in dm if not x["free"]],
             overlaps=[(x["part"], x["against"], x["overlap [mm3]"]) for x in ov], leak=cl["leak [mm3]"],
             leak_regions=cl["leak regions"], no_fit=[k for k in P.index if not P.loc[k, "fits"]],
             segments=int(((P["kind"] == "lower") & P.index.str.contains("_UR_")).sum()),
             cuts=[F.layout["cuts_x"], F.layout["cuts_y"]], X=F.layout["X"], Y=F.layout["Y"],
             notes=F.layout.get("cut_notes", []) + F.layout.get("piece_notes", []))
    r["ok"] = bool(r["free"] and not r["overlaps"] and r["leak_regions"] == 0 and not r["no_fit"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*", default=KEYS)
    ap.add_argument("--preset", default="WB2.0")
    ap.add_argument("--fractions", default="0.08,0.3,0.7,0.92")
    ap.add_argument("--out", default=str(st.OUT / "sweep.json"))
    a = ap.parse_args()
    rows = []
    todo, ranges = designs(a.preset, a.keys, tuple(float(f) for f in a.fractions.split(",")))
    for name, inputs, keep in todo:
        t0 = time.time()
        try:
            r = check(inputs, keep)
        except Exception as e:                        # a design the rules cannot build is a result too
            r = dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
        r = dict(design=name, s=round(time.time() - t0, 1), **r)
        rows.append(r)
        print(f"{name:14s} {'OK' if r['ok'] else 'FAIL':4s} {r['s']:6.1f} s  "
              + (r.get("error") or f"blocked {r['blocked']} overlaps {r['overlaps']} leak {r['leak']} "
                                   f"no fit {r['no_fit']} notes {r['notes']}"), flush=True)
        json.dump(dict(preset=a.preset, ranges=ranges, rows=rows), open(a.out, "w"), indent=1, default=str)
    print(f"{sum(r['ok'] for r in rows)} of {len(rows)} designs pass every check")


if __name__ == "__main__":
    main()
