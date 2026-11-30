"""The coupons as jobs (user, 3 Nov 2026: "give me the options to change the material by myself and run it again manual in the html and you need to save it as a cache,
like a job"). One job is one law, one element and one set of parameters on both coupons, in calibration/WB2.0-LC3/coupon_jobs/<id>/: job.json, status.json, the runs of
outputs/run_bending.py and <kind>_results.json for the page. The id is a hash of the parameters, so the same input never runs twice.

submit(p): the job of the parameters p, started in a process of its own unless it is on the disk, so that it outlives the kernel. listing(): all jobs with their status and curves.
results(id, kind): the record for the page. python -m fesolver.coupon_jobs <id>: the worker."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JOBS = ROOT / "calibration" / "WB2.0-LC3" / "coupon_jobs"
GEO = dict(span=500.0, over=20.0, b=100.0, h=15.0, n_r=7, l_r=12.7, z_r=7.5, c=5.0, A_r=1.85, A_weft=0.67, l_e=30.0, gauge=300.0)
W_MAX = {"bending": "60", "tension": "5"}                 # the deflection, the elongation over the gauge length [mm]

#: key: the label, the rule (a positional argument for the TET10, a flag for the wedge)
ELEMENTS = {"w12s9e": ("wedge 12, 3 x 9 Simpson, enhanced", ["shell=3x9se"]), "w12s7e": ("wedge 12, 3 x 7 Simpson, enhanced", ["shell=3x7se"]),
            "w12s5e": ("wedge 12, 3 x 5 Simpson, enhanced", ["shell=3x5se"]), "w12s3e": ("wedge 12, 3 x 3 Simpson, enhanced", ["shell=3x3se"]),
            "w12l9e": ("wedge 12, 3 x 9 layers, enhanced", ["shell=3x9le"]), "w12s9": ("wedge 12, 3 x 9 Simpson (ATENA)", ["shell=3x9s"]),
            "tet4": ("TET10, 4 points (ATENA)", []), "tet14": ("TET10, 14 points", [])}
LAWS = {"m7": "M7", "c2": "Cementitious2"}

#: key, label, unit, default: the parameters of a job, the same for both laws; s_F and the band act where the law has them. The defaults: the common set of the tension coupons, outputs/tension_calibration.py
#: 16 Nov 2026 (user: "it is cracking too late, reduce fctm", "and ajust the E of the textile", "so each matches the mean of experiments"): f_t and E_r
#: fitted on both coupons on the TET10 FE (G_F 0.95 held, f_ru at the textile's failure strain 1.449 %): the section model's minimax gave
#: f_t 2.99, E_r 105 GPa; on the FE, Cementitious2: tension 5.4 %, bending 4.7 % (f_t 2.49: 6.8 / 6.2 %, E_r 115 GPa: 6.6 / 3.0 %). Before: 4.45, 110 GPa, 1578.6.
PARAMS = [("E", "E", "MPa", 33500.0), ("f_c", "f_c", "MPa", 89.5), ("f_t", "f_t, mean", "MPa", 2.99), ("m", "Weibull modulus of f_t, 0 = uniform", "-", 0.0), ("l_f", "strip of the f_t field along x, 0 = per element", "mm", 30.0), ("seed", "seed of the field", "-", 0),
          ("G_F", "G_F", "N/mm", 0.95), ("c_ts", "c_ts, tension stiffening", "-", 0.0), ("s_c", "crack spacing, 0 = element", "mm", 0.0), ("s_F", "s_F, crack shear (Cementitious2)", "-", 20.0),
          ("eps_cp", "eps_cp, plastic strain at f_c", "-", 0.002), ("w_d", "w_d, crushing displacement", "mm", 0.5), ("r_c", "r_c, strength of cracked concrete, limit", "-", 0.2),
          ("E_r", "E_r", "MPa", 105000.0), ("f_ru", "f_ru", "MPa", 1506.8), ("z_r", "height of the textile", "mm", 7.5),
          ("s_T", "crack spacing of the tension coupons, 0 = the law as it is", "mm", 40.7), ("G_c", "G_F of a crack, with s_T", "N/mm", 0.156),
          ("dw", "bending: the step after w = 2 mm", "mm", 0.5), ("substep", "halvings of a step that does not converge", "-", 3.0),
          ("consistent", "Cementitious2: 1 = the consistent tangent, 0 = the secant only", "-", 0.0),
          ("equiv", "Cementitious2: 1 = paired with M7 as in the modules (nlrun.laws_of), 0 = ATENA's compression", "-", 1.0), ("l_e", "element size", "mm", 22.5), ("max_it", "iterations per step at most", "-", 150.0), ("nostall", "1 = no stall rule: the secant iterates to max_it", "-", 1.0),
          ("gnl", "tension coupon: 1 = geometrically nonlinear (the pull of the rovings keeps the cracked coupon straight), TET only", "-", 1.0)]
OFF = ("s_T", "G_c")                                      # not in the hash without a spacing: the jobs from before them keep their ids
#: the stepping of the jobs before 16 Nov 2026 (2 mm steps after w = 2 mm, no halving): in the hash only when it differs, so those jobs keep their ids
LEGACY = {"dw": 2.0, "substep": 0.0, "consistent": 1.0, "l_e": 30.0, "max_it": 40.0, "nostall": 0.0, "equiv": 0.0, "gnl": 0.0}
# 19 Nov 2026 (user: "why my M7 tension coupon is bending? it should only stretch"): once a crack runs through the 15 mm the section holds
# by the rovings alone, on the mid-plane (z_r = h/2), a hinge; several cracks make a chain of hinges that bows sideways at no cost in a
# geometrically linear run (M7 job m7_tet4_4db6fe1d6d: 7.5 mm at mid-length at 3.8 mm of elongation, 5 to 13 mm in every M7 job that
# reached the rovings). The pull of the rovings straightens the chain only with the geometric nonlinearity: gnl 1 for the tension coupon
# (TET; the wedges have no Total Lagrangian form), and the grips hold both ends across (outputs/run_bending.py).
# 16 Nov 2026 (user: "use TET, because the module also use tet"): TET10 with 4 Gauss points at the l_e of the WB2.0 module, as the Simulation's nlrun; and the wedge test
# D (scratchpad conv/): without the stall rule and with up to 150 iterations the secant reached 18 mm with 6 of 72 steps out of equilibrium (the job: 37 of 126).
# 16 Nov 2026, bending coupon of Cementitious2 to 16 mm (scratchpad conv/): the consistent tangent broke down at w = 14 mm for good (430 -> 738 N,
# the same with halving to 1/32, and also without the spacing law at 12 mm); with the secant only the steps without equilibrium stay single and
# the force follows the rise (410-454 N from 11.5 to 16 mm). M7 iterates with its secant anyway.
DEFAULTS = dict({k: v for k, _, _, v in PARAMS}, law="m7", element="tet4")      # TET10 as the modules (16 Nov 2026); the wedge was the default before


def _clean(p):
    """The parameters of a job in a canonical form, whatever the page sends."""
    q = dict(DEFAULTS, **{k: v for k, v in (p or {}).items() if k in DEFAULTS})
    q = {k: (v if k in ("law", "element") else float(v)) for k, v in q.items()}      # numbers as floats, so that the hash of an input is one
    if q["law"] not in LAWS or q["element"] not in ELEMENTS:
        raise ValueError("unknown law or element: %s, %s" % (q["law"], q["element"]))
    return q


def job_id(p):
    q = _clean(p)
    return "%s_%s_%s" % (q["law"], q["element"], hashlib.sha1(json.dumps({k: q[k] for k in sorted(q) if (q["s_T"] > 0 or k not in OFF) and not (k in LEGACY and q[k] == LEGACY[k]) and not (k in ("consistent", "equiv") and q["law"] == "m7")}, sort_keys=True).encode()).hexdigest()[:10])


def _status(d, **kw):
    f = d / "status.json"; s = json.loads(f.read_text()) if f.exists() else {}
    s.update(kw, t=time.time()); tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(s)); tmp.replace(f)
    return s


def submit(p):
    """The id of the job of p, started unless it is on the disk and not failed."""
    q = _clean(p); i = job_id(q); d = JOBS / i; f = d / "status.json"
    if f.exists() and json.loads(f.read_text()).get("state") in ("done", "queued", "running"):
        return i
    d.mkdir(parents=True, exist_ok=True); (d / "job.json").write_text(json.dumps(q, indent=1))
    _status(d, state="queued", percent=0.0, stage="queued", created=time.time(), started=None, seconds=None, error=None)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    subprocess.Popen([sys.executable, "-m", "fesolver.coupon_jobs", i], cwd=ROOT, env=env, start_new_session=True, stdout=open(d / "worker.log", "w"), stderr=subprocess.STDOUT)
    return i


def _command(q, kind, d):
    """The run of a coupon."""
    pos = "14" if q["element"] == "tet14" else "4"
    cmd = [sys.executable, str(ROOT / "outputs" / "run_bending.py"), "1.0", "%d" % int(q["max_it"]), "30", W_MAX[kind], "iter", "10", str(d / (kind + ".json")), pos, "implicit", "mat=%sid" % q["law"], "rstrain", "snap", "stress"]
    cmd += [("steps=fine" if q["dw"] == 2.0 else "steps=dw:%r" % q["dw"])] if kind == "bending" else ["steps=tension", "tension"]
    if q["substep"] > 0:
        cmd += ["substep=%d" % int(q["substep"])]
    cmd += ["Er=%r" % q["E_r"], "fru=%r" % q["f_ru"], "ft=%r" % q["f_t"], "Gf=%r" % q["G_F"], "fc=%r" % q["f_c"], "E=%r" % q["E"], "ecp=%r" % q["eps_cp"], "wd=%r" % q["w_d"], "cts=%r" % q["c_ts"], "sf=%r" % q["s_F"], "fcred=%r" % q["r_c"],
            "geo=%s" % (d / "geo.json"), "status=%s" % (d / (kind + ".status.json"))] + ELEMENTS[q["element"]][1]
    cmd += ["equiv", "envelope"] if q["law"] == "m7" else ["form=compliance"] + (["tangent=consistent"] if q["consistent"] else []) + (["equiv"] if q["equiv"] else [])   # M7 has its secant only and needs the envelope, Cementitious2 has the compression of ATENA
    if q["m"] > 0:
        cmd += ["ftm=%r" % q["m"], "seed=%d" % int(q["seed"])] + (["ftl=%r" % q["l_f"]] if q["l_f"] > 0 else [])
    if q["s_c"] > 0:
        cmd += ["bandfix=%r" % q["s_c"]]
    if q["s_T"] > 0 and q["element"].startswith("w"):                    # the spacing law takes the moment of a section from the points through the depth: a wedge only
        cmd += ["spacing=%r" % q["s_T"], "gfc=%r" % q["G_c"]]
    if q["nostall"]:
        cmd += ["nostall"]
    if kind == "tension" and q.get("gnl") and not q["element"].startswith("w"):
        cmd += ["gnl"]
    return cmd


def work(i):
    """The worker of a job: both coupons at once, then their records for the page."""
    from . import coupon_html as ch
    d = JOBS / i; q = json.loads((d / "job.json").read_text()); t0 = time.time(); env = dict(os.environ)
    (d / "geo.json").write_text(json.dumps(dict(GEO, z_r=q["z_r"], l_e=q["l_e"])))
    _status(d, state="running", stage="M7 fitted to f_t, f_c, G_F at the band (new concretes take minutes)" if q["law"] == "m7" else "running", started=t0)
    live = {k: subprocess.Popen(_command(q, k, d), cwd=ROOT, env=env, stdout=open(d / (k + ".log"), "w"), stderr=subprocess.STDOUT) for k in ("bending", "tension")}
    while any(p.poll() is None for p in live.values()):
        pc = {}
        for k in live:
            f = d / (k + ".status.json")
            try:
                pc[k] = json.loads(f.read_text()).get("percent", 0.0)
            except (OSError, ValueError):
                pc[k] = 0.0
        if any(pc.values()):
            _status(d, percent=0.45 * (pc["bending"] + pc["tension"]), stage="bending %.0f %%, tension %.0f %%" % (pc["bending"], pc["tension"]))
        time.sleep(2.0)
    bad = [k for k, p in live.items() if p.returncode]
    if bad:
        tail = (d / (bad[0] + ".log")).read_text().strip().splitlines()[-1][:300]
        return _status(d, state="failed", stage="%s failed" % bad[0], error=tail, seconds=time.time() - t0)
    _status(d, percent=90.0, stage="the fields of the page")
    for k in live:
        ch.results(d / (k + ".json"), name="%s, %s, %s coupon" % (LAWS[q["law"]], ELEMENTS[q["element"]][0], k)).save(d / (k + "_results.json"))
    return _status(d, state="done", percent=100.0, stage="done", seconds=time.time() - t0)


def _curve(d, k):
    f = d / (k + ".json")
    if not f.exists():
        return None
    from .coupon_html import CONVERGED
    R = json.loads(f.read_text()); r = np.asarray(R["relres"], float) <= CONVERGED                # the curve holds the converged steps
    return dict(w=np.round(np.asarray(R["w_mm"])[r], 3).tolist(), F=np.round(np.asarray(R["F_N"])[r], 1).tolist(), broken=np.asarray(R["broken"])[r].tolist(), steps=len(r), converged=int(r.sum()), seconds=round(float(R.get("dt_s", 0.0)), 1))


def listing():
    """Every job, newest first: its parameters, its status and its curves."""
    out = []
    if not JOBS.exists():
        return out
    for d in JOBS.iterdir():
        if not (d / "job.json").exists() or not (d / "status.json").exists():
            continue
        s = json.loads((d / "status.json").read_text()); q = {**DEFAULTS, "s_T": 0.0, **LEGACY, **json.loads((d / "job.json").read_text())}     # a job from before the spacing or the finer steps ran without them
        out.append(dict(id=d.name, params=q, status=s, curves={k: _curve(d, k) for k in ("bending", "tension")} if s.get("state") == "done" else {}))
    return sorted(out, key=lambda j: -j["status"].get("created", 0.0))


def results(i, kind):
    """The record of the page of a coupon of a job, as the text of its file."""
    f = JOBS / i / (kind + "_results.json")
    if not f.exists():
        raise FileNotFoundError("no results of %s, %s" % (i, kind))
    from . import coupon_html as ch
    if f.stat().st_mtime < ch.code_time():                    # a record older than the code that writes it lacks what that code added
        refresh(i, kind)
    return f.read_text(encoding="utf-8")


def refresh(i, kind):
    """The record of a coupon of a job written again from its run, no run again."""
    from . import coupon_html as ch
    q = json.loads((JOBS / i / "job.json").read_text())
    ch.results(JOBS / i / (kind + ".json"), name="%s, %s, %s coupon" % (LAWS[q["law"]], ELEMENTS[q["element"]][0], kind)).save(JOBS / i / (kind + "_results.json"))


if __name__ == "__main__":
    try:
        work(sys.argv[1])
    except Exception as e:                                    # the page shows the message
        _status(JOBS / sys.argv[1], state="failed", stage="failed", error="%s: %s" % (type(e).__name__, e))
        raise


def export_job(i, out, suffix=""):
    """Both coupons of a finished job as runs of the Simulation's output folder (its run list and the comparison of the curves):
    coupon_<tension|bending>_<Cem2|M7><suffix>_results.json and the explorer page. Returns the names."""
    from . import coupon_html as ch
    d = JOBS / i; q = json.loads((d / "job.json").read_text()); lab = {"c2": "Cem2", "m7": "M7"}[q["law"]]; names = []
    for kind in ("tension", "bending"):
        if (d / (kind + ".json")).exists():
            n = f"coupon_{kind}_{lab}{suffix}"; ch.export(d / (kind + ".json"), Path(out), name=n); names.append(n)
            stale = Path(out) / f"{n}_curve.json"                         # the cached curve of an earlier record of that name
            if stale.exists():
                stale.unlink()
    return names
