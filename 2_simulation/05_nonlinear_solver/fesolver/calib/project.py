"""A calibration project: one folder under calibration/ with

    project.json        the inputs (specimens, concrete, test options, calibration settings), written by the app
    tests/tension/      the tension test files, one per specimen (dropped in by the user)
    tests/bending/      the three-point bending test files
    tests/module/       the force and deflection of module tests, for a calibration on the module
    results/            the caches of the runs; calibration.json, the latest calibration on the coupons
    job_calibration/    the jobs (fesolver.calib.jobs), one folder per job

load(folder): the inputs with the defaults filled in (the WB2.0 coupons of the LC3 campaign); save(folder, P).
scan(folder, P): every test file conditioned (experiments.condition), the mean and the statistics per kind, for the
page and for the engine."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from . import experiments as ex

ROOT = Path(__file__).resolve().parents[2] / "calibration"        # 10_Modeling/calibration

DEFAULTS = {
    "name": "",
    "description": "",
    "specimens": {
        # the tension coupon: cross-section b x h, the rovings along the load n_r x A_r, the gauge length of the
        # transducers and the mean crack spacing counted on the gauge after the test (the band of the point law)
        "tension": {"b": 100.0, "h": 15.0, "gauge": 300.0, "n_r": 7, "A_r": 1.85, "crack_spacing": 40.7},
        # the three-point bending coupon: span between the support lines, overhang beyond them, cross-section b x h,
        # the warp (along the span) n_r rovings at the spacing s_r of area A_r, the weft at the same spacing of area
        # A_weft, both at the depth z_r above the underside and set back c from the edges
        "bending": {"span": 500.0, "overhang": 20.0, "b": 100.0, "h": 15.0, "n_r": 7, "spacing": 12.7, "A_r": 1.85,
                    "A_weft": 0.67, "z_r": 7.5, "edge": 5.0},
    },
    # measured and held: the modulus (prisms), the compressive strength (cylinders), Poisson's ratio; both laws are made
    # equivalent at the band where they run (docs/material_equivalence.md), so the strain at the compressive peak is M7's
    "concrete": {"E": 33500.0, "f_c": 89.5, "nu": 0.2},
    "tests": {k: {"force": None, "measure": [], "files": {}} for k in ex.KINDS},
    "averaging": {"tension": {"n": 400, "window": 21, "blend": [1.5e-3, 2.0e-3]},
                  "bending": {"n": 400, "window": 21, "blend": [3.0, 4.0]},
                  "module": {"n": 400, "window": 21, "blend": None}},
    "calibration": {
        "laws": {"m7": True, "c2": True},
        "common": True,
        # the trust-region search on the linearised misfits (fesolver.calib.search): the box, and the start, by default
        # the set of the section (fesolver.calib.section), in seconds
        "search": {"free": ["f_t", "G_F", "E_r"], "start": "section", "start_set": {"f_t": 3.5, "G_F": 1.0, "E_r": 115000.0}, "delta": 4.0, "max_iter": 15,
                   "bounds": {"f_t": [1.5, 8.0], "G_F": [0.05, 3.0], "E_r": [90000.0, 230000.0]}},
        # the element sizes of a mesh convergence job (fesolver.calib.jobs)
        "mesh_study": {"sizes": [40.0, 30.0, 20.0, 15.0]},
        "fe": {"mesh": 30.0, "w_max": 60.0, "parallel": 10},
    },
}

LAW_NAMES = {"m7": "M7", "c2": "Cementitious2"}


def _merge(d, u):
    for k, v in (u or {}).items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            _merge(d[k], v)
        else:
            d[k] = v
    return d


def projects():
    """The project folders under calibration/, newest change first."""
    ROOT.mkdir(exist_ok=True)
    out = []
    for p in ROOT.iterdir():
        if p.is_dir() and not p.name.startswith((".", "_")):
            q = load(p); r = p / "results" / "calibration.json"
            n = {k: len(ex.files(p / "tests" / k)) for k in ex.KINDS}
            out.append(dict(name=p.name, description=q.get("description", ""), tests=n, calibrated=r.exists(),
                            modified=max([f.stat().st_mtime for f in p.rglob("*") if f.is_file()] or [p.stat().st_mtime])))
    return sorted(out, key=lambda d: -d["modified"])


def create(name, template=None):
    """A new project folder with its test folders; the inputs of template (a project name) or the defaults."""
    name = "".join(c for c in name.strip() if c.isalnum() or c in "-_. ").strip()
    if not name:
        raise ValueError("a project needs a name")
    folder = ROOT / name
    if folder.exists():
        raise ValueError("project %s exists" % name)
    for k in ex.KINDS:
        (folder / "tests" / k).mkdir(parents=True)
    P = load(ROOT / template) if template else copy.deepcopy(DEFAULTS)
    P.update(name=name)
    P["tests"] = copy.deepcopy(DEFAULTS["tests"])
    save(folder, P)
    return folder


def load(folder):
    folder = Path(folder); f = folder / "project.json"
    P = copy.deepcopy(DEFAULTS)
    if f.exists():
        _merge(P, json.loads(f.read_text(encoding="utf-8")))
    P["name"] = P.get("name") or folder.name
    return P


def save(folder, P):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    (folder / "project.json").write_text(json.dumps(P, indent=1, ensure_ascii=False), encoding="utf-8")


def stiffness(P, kind, E_r=None):
    """The elastic stiffness k0 of a specimen for the preload shift: tension (E A_c + E_r A_f) per unit strain [N],
    bending 48 E I / L^3 [N/mm]."""
    E = P["concrete"]["E"]
    if kind == "module":
        return None                                               # no formula: from the tests (experiments.secant)
    if kind == "tension":
        t = P["specimens"]["tension"]
        return E * t["b"] * t["h"] + (E_r or 120000.0) * t["n_r"] * t["A_r"]
    s = P["specimens"]["bending"]
    return 48.0 * E * s["b"] * s["h"] ** 3 / 12.0 / s["span"] ** 3


def scan(folder, P=None, E_r=None, full=False):
    """Per kind: every file with its options, conditioned curve (decimated unless full), peak and notes or error; the
    curves of the included tests; their mean and the statistics."""
    folder = Path(folder); P = P or load(folder)
    out = {}
    for kind in ex.KINDS:
        T = P["tests"][kind]; rows, curves = [], []
        for path, ok in ex.files(folder / "tests" / kind):
            o = dict(T.get("files", {}).get(path.name, {}))
            if T.get("force") and "force" not in o:
                o["force"] = T["force"]
            if T.get("measure") and "measure" not in o:
                o["measure"] = T["measure"]
            row = dict(file=path.name, label=o.get("label") or path.stem, include=bool(o.get("include", True)) and ok, options=o)
            if not ok:
                row.update(error="binary testXpert file: export it as ASCII (.txt) into this folder", include=False)
                rows.append(row); continue
            try:
                c = ex.condition(path, kind, o, gauge=P["specimens"]["tension"]["gauge"])
            except Exception as e:                                  # an unreadable file is listed with its error
                row.update(error="%s" % e, include=False); rows.append(row); continue
            x, F = (c["x"], c["F"]) if full else ex.decimate(c["x"], c["F"])
            row.update(F_max=c["F_max"], x_peak=c["x_peak"], preload=c["preload"], rows=c["n_rows"], force=c["force"],
                       measure=c["measure"], columns=c["columns"], format=c["format"], notes=c["notes"], x=list(map(float, x)), F=list(map(float, F)))
            rows.append(row)
            if row["include"]:
                curves.append((row["label"], c["x"], c["F"], c["preload"]))
        res = dict(files=rows, n=len(curves))
        if curves:
            a = P["averaging"][kind]; k0 = stiffness(P, kind, E_r) or ex.secant([c[1:] for c in curves])
            g, m, raw = ex.mean_curve([c[1:] for c in curves], k0, n=a["n"], blend=a["blend"], win=a["window"])
            xf = ex.failure_points([c[1:] for c in curves], k0); Fm = [float(c[2][-1]) for c in curves]
            res.update(mean=dict(x=g.tolist(), F=m.tolist()), end=float(g[-1]),
                       stats=dict(F_max=_stats(Fm), x_peak=_stats(xf)), k0=k0)
            if full:
                res["curves"] = curves
        out[kind] = res
    return out


def _stats(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0, min=float(v.min()), max=float(v.max()),
                cov=float(v.std(ddof=1) / v.mean()) if len(v) > 1 and v.mean() else 0.0, values=v.tolist())
