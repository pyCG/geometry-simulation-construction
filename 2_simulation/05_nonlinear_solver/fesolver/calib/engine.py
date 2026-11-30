"""The calibration of a project by the trust-region search (fesolver.calib.search), with the project's tests, specimens and
concrete; docs/calibration_c2_m7.tex Sec. 5. It runs as a job (fesolver.calib.jobs): every FE run is a case with its state
and its percent in the status of the job, and the runs stay in the project's cache, so a later job reads them.

E and f_c are held as measured; f_t, G_F and E_r are searched with the rupture off, on the coupons or on a module. On the
coupons a point is one run of each: the tension coupon as the point law F(eps) = A_c sigma_c(eps) + A_f E_r eps (the concrete at
the band of the mean crack spacing, the rovings linear), the bending coupon in 3-D (outputs/run_bending.py with the project's
geometry). On a module a point is one nonlinear run of the model of the Simulation (fesolver.nlrun), against the module
tests. The misfit is the rms against the tests' mean over the mean's largest force; a set is where the largest misfit is
least. The search starts from the set of the section (fesolver.calib.section), in seconds, or from a given set. Each law alone
runs at once on half the cores, then the set common to both starts in the middle of the two. The bending coupons failed by
crushing, with the rovings far from rupture, so the roving strength comes from the tension tests alone: f_ru = E_r eps_u /
1.01, eps_u the mean of their failure strains.
Engine(folder, job=<job folder>).run(): the whole calibration -> <job>/result.json, progress in <job>/status.json; a job on
the coupons also writes results/calibration.json, the latest one."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import project as pj
from . import search as ts

SOLVER = Path(__file__).resolve().parents[2]                    # 10_Modeling
OUT = SOLVER / "outputs"
sys.path.insert(0, str(OUT))
import module_calibration as mc                                  # noqa: E402  the M7 constants of (E, f_t, f_c, G_F)


_FITS = threading.Lock()


def hms(sec):
    sec = int(round(sec)); return "%dh%02dm%02ds" % (sec // 3600, sec % 3600 // 60, sec % 60)


def hordijk(x):
    """Hordijk softening sigma/f_t over x = w/w_c (c1 = 3, c2 = 6.93), zero beyond w_c."""
    x = np.asarray(x, float)
    s = (1 + (3 * x) ** 3) * np.exp(-6.93 * x) - x * 28 * np.exp(-6.93)
    return np.where(x < 1, np.maximum(s, 0.0), 0.0)


def geometry(P):
    """The coupon of run_bending.py (flag geo=) from the project's bending specimen and element size."""
    B = P["specimens"]["bending"]; f = lambda v: float(v)   # noqa: E731  floats, so that 100 and 100.0 name the same run
    return dict(span=f(B["span"]), over=f(B["overhang"]), b=f(B["b"]), h=f(B["h"]), n_r=int(B["n_r"]), l_r=f(B["spacing"]), z_r=f(B["z_r"]), c=f(B["edge"]),
                A_r=f(B["A_r"]), A_weft=f(B["A_weft"]), l_e=f(P["calibration"]["fe"]["mesh"]))


def run_hash(P, law):
    """The part of a bending run's name that holds what is not in its values: law, E, f_c, geometry, deflection."""
    parts = (law, float(P["concrete"]["E"]), float(P["concrete"]["f_c"]), geometry(P), float(P["calibration"]["fe"]["w_max"]), "equiv")
    piece = float(P["calibration"]["fe"].get("piece", 10.0))    # the roving piece length [mm]; the runs of the default keep their names
    if piece != 10.0:
        parts += ("piece", piece)
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:10]


class Status:
    """<job>/status.json: the stages with done/total, the cases with their state and percent, the log, the times."""

    def __init__(self, path, stages):
        self.path, self.t0 = Path(path), time.time()
        self.lock = threading.RLock()                            # each law's search reports from its own thread
        self.path.with_name("run.pid").write_text(str(os.getpid()))              # the app tells a live run from an interrupted one
        self.d = dict(state="running", started=self.t0, stage=None, stages=stages, cases=[], log=[], error=None, pid=os.getpid())
        self.write()

    def write(self):
        with self.lock:
            self.d["updated"] = time.time(); self.d["elapsed_s"] = time.time() - self.t0
            tmp = self.path.with_suffix(".tmp"); tmp.write_text(json.dumps(self.d), encoding="utf-8"); tmp.replace(self.path)

    def log(self, msg):
        line = "[%s] %s" % (hms(time.time() - self.t0), msg)
        with self.lock:
            print(line, flush=True); self.d["log"] = (self.d["log"] + [line])[-400:]; self.write()

    def stage(self, key, **kw):
        with self.lock:
            s = next(s for s in self.d["stages"] if s["key"] == key)
            if kw.get("state") == "running" and s.get("state") != "running":
                s["t0"] = time.time()
            if kw.get("state") == "done" and "t0" in s:
                s["dt_s"] = time.time() - s["t0"]
            s.update(kw); self.d["stage"] = key; self.write()

    def case(self, cid, write=True, **kw):
        """A case of the job, created at its first mention, in that order."""
        with self.lock:
            c = next((c for c in self.d["cases"] if c["id"] == cid), None)
            if c is None:
                c = dict(id=cid, n=len(self.d["cases"]) + 1, state="queued", percent=0.0); self.d["cases"].append(c)
            c.update(kw)
            if write:
                self.write()
            return c


def read_status(path):
    """The status file of a run, None while it does not exist or is being replaced."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def launch(status, items, parallel, cores):
    """Run the cases, at most parallel at once on the cores; item: dict(id, label, cmd, log, status); the percent of each from
    the status file its run writes."""
    procs = min(int(parallel), max(1, cores))
    nt = str(max(1, cores // max(1, min(procs, len(items)))))
    env = dict(os.environ, OMP_NUM_THREADS=nt, OPENBLAS_NUM_THREADS=nt, MKL_NUM_THREADS=nt, MPLBACKEND="Agg", FESOLVER_FIT_PROCS="1")
    todo, run, times = list(items), [], []
    while todo or run:
        while todo and len(run) < procs:
            it = todo.pop(0); it["t0"] = time.time(); Path(it["status"]).unlink(missing_ok=True)
            it["proc"] = subprocess.Popen(it["cmd"], cwd=SOLVER, stdout=open(it["log"], "w"), stderr=subprocess.STDOUT, env=env)
            status.case(it["id"], state="running", percent=0.0, started=time.time()); run.append(it)
        time.sleep(2)
        for it in run:
            q = read_status(it["status"])
            if q:
                status.case(it["id"], write=False, percent=float(q.get("percent", 0.0)), note=q.get("stage", ""), elapsed_s=time.time() - it["t0"])
        for it in [r for r in run if r["proc"].poll() is not None]:
            run.remove(it); rc = it["proc"].returncode; dt = time.time() - it["t0"]; times.append(dt)
            if rc == 0:
                status.case(it["id"], write=False, state="done", percent=100.0, dt_s=dt, note="")
            else:
                tail = Path(it["log"]).read_text(errors="replace").strip().splitlines()[-1:] if Path(it["log"]).exists() else []
                status.case(it["id"], write=False, state="failed", dt_s=dt, note=tail[0] if tail else "exit %d" % rc)
            status.log("%s: %s in %s" % (it["label"], "done" if rc == 0 else "FAILED (exit %d)" % rc, hms(dt)))
        status.write()
    return times


class Engine:
    def __init__(self, folder, recalculate=False, job=None):
        self.dir = Path(folder).resolve(); self.res = self.dir / "results"; self.res.mkdir(exist_ok=True)
        self.P = pj.load(self.dir); self.recalc = recalculate
        self.job = Path(job).resolve() if job else None
        self.spec = json.loads((self.job / "job.json").read_text(encoding="utf-8")) if job else {}
        if self.spec.get("calibration"):                         # the settings of the job, as they were when it was built
            pj._merge(self.P["calibration"], copy.deepcopy(self.spec["calibration"]))
        self.target = self.spec.get("target", "coupons")
        C, T, B = self.P["concrete"], self.P["specimens"]["tension"], self.P["specimens"]["bending"]
        self.E, self.f_c, self.nu = float(C["E"]), float(C["f_c"]), float(C["nu"])
        self.A_c, self.A_f, self.s = T["b"] * T["h"], T["n_r"] * T["A_r"], float(T["crack_spacing"])
        self.cal = self.P["calibration"]
        self.geo = geometry(self.P)
        sc = pj.scan(self.dir, self.P, full=True)
        self.tests = {k: [c[1:] for c in sc[k].get("curves", [])] for k in sc}
        self.labels = {k: [c[0] for c in sc[k].get("curves", [])] for k in sc}
        for k in (("tension", "bending") if self.target == "coupons" else ("module",)):
            if len(self.tests[k]) < 1:
                raise ValueError("no %s test included: put the files into tests/%s/" % (k, k))
        if self.tests["bending"]:
            a = self.P["averaging"]["bending"]
            self.gm, self.Fb, _ = pj.ex.mean_curve(self.tests["bending"], pj.stiffness(self.P, "bending"), n=a["n"], blend=a["blend"], win=a["window"])
            self.w_fail = float(np.mean(pj.ex.failure_points(self.tests["bending"], pj.stiffness(self.P, "bending"))))
        if self.target == "module":
            a = self.P["averaging"]["module"]; k0 = pj.ex.secant(self.tests["module"])
            self.gmm, self.Fm, _ = pj.ex.mean_curve(self.tests["module"], k0, n=a["n"], blend=a["blend"], win=a["window"])
            self.module = self.spec["module_case"]
        self.laws = [l for l in ("m7", "c2") if self.cal["laws"].get(l)]
        self.status = None
        self.fresh = set()                                       # the runs of this calculation, once each when it recalculates
        self.iter = {}                                           # the iteration of each search, for the cases it builds

    # ---- the tests ----------------------------------------------------------------------------------------------
    def tension_mean(self, E_r):
        a = self.P["averaging"]["tension"]
        g, m, _ = pj.ex.mean_curve(self.tests["tension"], self.E * self.A_c + E_r * self.A_f, n=a["n"], blend=a["blend"], win=a["window"])
        return g, m

    def eps_u_tension(self, E_r):
        v = pj.ex.failure_points(self.tests["tension"], self.E * self.A_c + E_r * self.A_f)
        return float(np.mean(v)), v

    # ---- the concrete of the point -------------------------------------------------------------------------------
    def reachable(self, law, f_t, G_F, band=None):
        """Whether M7 reaches G_F at f_t at the band (the point law's by default); Cementitious2 always."""
        return law == "c2" or mc.m7_band(self.E, float(f_t), self.f_c, float(G_F), band or self.s) is not None

    def sigma_c(self, law, f_t, G_F, eps):
        """The concrete stress of the point at the band of the mean crack spacing: M7 (its uniaxial point) or
        Cementitious2 (linear to f_t, Hordijk over w_c = 5.14 G_F/f_t)."""
        eps = np.asarray(eps, float)
        if law == "c2":
            e_cr = f_t / self.E
            return np.where(eps <= e_cr, self.E * eps, f_t * hordijk((eps - e_cr) * self.s / (5.14 * G_F / f_t)))
        from fesolver import microplane as mp
        q = mc.m7_band(self.E, float(f_t), self.f_c, float(G_F), self.s)     # the constants at the band of the point
        s, _, _ = mp.uniaxial(mp.M7(E=self.E, nu=self.nu, fc=self.f_c, k1=q["k1"], c17=q["c17"], h0=q["h0"]), eps, h=self.s)
        return s

    # ---- the bending runs ----------------------------------------------------------------------------------------
    def bend_path(self, law, f_t, G_F, E_r):
        h = run_hash(self.P, law)
        return self.res / law / "bend" / ("%s_ft%g_Gf%g_Er%.0f.json" % (h, f_t, G_F, E_r))

    def coupon_band(self, geo):
        """The mean element band of the bending coupon's mesh (run_bending.py bandonly), cached per geometry."""
        f = self.res / ("band_%s.json" % hashlib.sha1(geo.read_bytes()).hexdigest()[:10])
        if not f.exists():
            out = subprocess.run([sys.executable, str(OUT / "run_bending.py"), "1.0", "40", "30", "%g" % self.cal["fe"]["w_max"], "iter", "10", "band.json", "4",
                                  "geo=%s" % geo, "bandonly"], cwd=SOLVER, capture_output=True, text=True).stdout
            f.write_text(out.strip().splitlines()[-1])
        return json.loads(f.read_text())

    def fits(self, fits, cores, law):
        """The M7 constants a set of runs needs, as a case of the job when any is to be computed."""
        c = json.load(open(mc.EQ_CACHE)) if mc.EQ_CACHE.exists() else {}
        todo = [a for a in dict.fromkeys(tuple(a) for a in fits) if not mc._cached(a, c)]
        if not todo:
            return
        cid = "fits:%s:%d" % (law, len(self.status.d["cases"]))
        self.status.case(cid, kind="fit", target="material constants", law=law, label="constants of M7 at the bands, %d fits" % len(todo), state="running", started=time.time())
        t0 = time.time()
        with _FITS:                                              # one set of fits at a time: their pool does not share threads
            mc.prepare(fits, min(9, max(1, cores)), on_progress=lambda d, n: self.status.case(cid, percent=100.0 * d / n, note="%d of %d fits" % (d, n)))
        self.status.case(cid, state="done", percent=100.0, dt_s=time.time() - t0, note="")

    def case_base(self, law, p, target):
        return dict(kind="fe", target=target, law=law, f_t=p[0], G_F=p[1], E_r=p[2], iteration=self.iter.get(law))

    def bending(self, law, points, stage=None, cores=10):
        """The 3-D bending coupon with the rupture off at the points (f_t, G_F, E_r), the runs not cached in parallel on
        the cores (run_bending.py mat=<law>id ft= Gf= fc= E= Er= fru=1e6 geo=)."""
        geo = self.res / "geometry.json"
        with _FITS:
            if not geo.exists() or geo.read_text() != json.dumps(self.geo):
                geo.write_text(json.dumps(self.geo))
        (self.res / law / "bend").mkdir(parents=True, exist_ok=True)
        kn = self.coupon_band(geo)["knots"]                    # both laws equivalent at the coupon's bands, before the runs
        fits = [a for f, g in sorted({(p[0], p[1]) for p in points}) for a in mc.mesh_args(self.E, float(f), self.f_c, float(g), law, kn)]
        if law == "m7":
            fits += [(self.E, float(f), self.f_c, float(g), self.s, False) for f, g in sorted({(p[0], p[1]) for p in points})]   # the band of the point law
        self.fits(fits, cores, law)
        items = []
        for p in points:
            f_t, G_F, E_r = p; out = self.bend_path(law, *p); cid = "bend:%s:%g:%g:%.0f" % (law, f_t, G_F, E_r); base = self.case_base(law, p, "bending coupon")
            base.update(l_e=self.geo["l_e"], run="%s/%s" % (law, out.stem))
            if not all(self.reachable(law, f_t, G_F, h) for h in list(kn) + [self.s]):
                self.status.case(cid, write=False, state="out of reach", note="M7 does not reach this G_F at this f_t", **base); continue
            if (law, p) in self.fresh or (not self.recalc and out.exists()):
                c = self.status.case(cid, write=False, **base)
                if c["state"] != "done":
                    q = json.loads(out.read_text()) if out.exists() else {}
                    c.update(state="done", percent=100.0, cached=True, dt_s=q.get("dt_s"))
                continue
            self.fresh.add((law, p)); self.status.case(cid, write=False, **base)
            st = out.with_suffix(".status.json")
            items.append(dict(id=cid, label="%s f_t %g G_F %g E_r %.0f" % (pj.LAW_NAMES[law], f_t, G_F, E_r), log=out.with_suffix(".log"), status=st,
                              cmd=[sys.executable, str(OUT / "run_bending.py"), "1.0", "40", "30", "%g" % self.cal["fe"]["w_max"], "iter", "%g" % float(self.cal["fe"].get("piece", 10.0)), str(out), "4", "implicit",
                                   "mat=%sid" % law, "steps=fine", "rstrain", "snap", "Er=%r" % float(E_r), "fru=1e6", "ft=%r" % float(f_t), "Gf=%r" % float(G_F),
                                   "fc=%r" % self.f_c, "E=%r" % self.E, "geo=%s" % geo, "status=%s" % st, "equiv"]))     # equiv: docs/material_equivalence.md
        self.status.write()
        if items:
            self.status.log("%s: %d bending runs, %d cached" % (pj.LAW_NAMES[law], len(items), len(points) - len(items)))
            launch(self.status, items, self.cal["fe"]["parallel"], cores)

    # ---- the runs of the module ----------------------------------------------------------------------------------------
    def module_analysis(self, law, p, f_ru=None, light=True):
        M = self.module.get("material") or {}; A = self.module.get("analysis") or {}
        return dict(law=law, E=self.E, nu=self.nu, f_t=p[0], f_c=self.f_c, G_F=p[1], E_r=p[2], f_ru=float(f_ru or 1e6), A_warp=float(M.get("A_warp", 1.85)), A_weft=float(M.get("A_weft", 0.67)),
                    n_steps=int(A.get("n_steps", 30)), tol=float(A.get("tol", 0.05)), max_iter=int(A.get("max_iter", 40)), piece=float(A.get("piece", 10.0)), rupture=f_ru is not None, light=light)

    def module_hash(self, law):
        keys = ("kind", "parameters", "assembly", "mesh_size", "tie", "self_weight", "supports", "loads")
        an = self.module_analysis(law, (0.0, 0.0, 0.0))
        parts = ({k: self.module.get(k) for k in keys}, {k: self.module.get("material", {}).get(k) for k in ("l_x", "l_y", "n_layers", "A_warp", "A_weft")}, law, self.E, self.f_c, an["n_steps"], an["tol"], an["max_iter"], an["piece"])
        return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:10]

    def module_name(self, law, p):
        return "%s_%s_ft%g_Gf%g_Er%.0f" % (self.module_hash(law), law, p[0], p[1], p[2])

    def module_knots(self, law):
        d = self.res / "module"; d.mkdir(parents=True, exist_ok=True)
        f = d / ("band_%s.json" % self.module_hash(law))
        if not f.exists():
            cf = d / ("band_%s_case.json" % self.module_hash(law)); cf.write_text(json.dumps(self.module))
            out = subprocess.run([sys.executable, "-m", "fesolver.nlrun", str(cf), "--bands"], cwd=SOLVER, capture_output=True, text=True)
            if out.returncode:
                raise RuntimeError("the mesh of the module: %s" % out.stderr.strip()[-300:])
            f.write_text(out.stdout.strip().splitlines()[-1])
        return json.loads(f.read_text())["knots"]

    def module_runs(self, law, points, cores):
        """One nonlinear run of the module of the job at the points, the rupture off, the curve only (fesolver.nlrun, light)."""
        d = self.res / "module"; d.mkdir(parents=True, exist_ok=True)
        kn = self.module_knots(law)
        self.fits([a for f, g in sorted({(p[0], p[1]) for p in points}) for a in mc.mesh_args(self.E, float(f), self.f_c, float(g), law, kn)], cores, law)
        items = []
        for p in points:
            f_t, G_F, E_r = p; name = self.module_name(law, p); meta = d / ("%s_nl_meta.json" % name); cid = "module:%s:%g:%g:%.0f" % (law, f_t, G_F, E_r); base = self.case_base(law, p, "module")
            base.update(l_e=float(self.module.get("mesh_size", 0)))
            if law == "m7" and not all(self.reachable(law, f_t, G_F, h) for h in kn):
                self.status.case(cid, write=False, state="out of reach", note="M7 does not reach this G_F at this f_t", **base); continue
            if (law, p) in self.fresh or (not self.recalc and meta.exists() and (read_status(meta) or {}).get("done")):
                c = self.status.case(cid, write=False, **base)
                if c["state"] != "done":
                    c.update(state="done", percent=100.0, cached=True, dt_s=(read_status(meta) or {}).get("seconds"))
                continue
            self.fresh.add((law, p)); self.status.case(cid, write=False, **base)
            cf = d / ("%s_input.json" % name); cf.write_text(json.dumps(dict(self.module, name=name, analysis=self.module_analysis(law, p))))
            items.append(dict(id=cid, label="module %s f_t %g G_F %g E_r %.0f" % (pj.LAW_NAMES[law], f_t, G_F, E_r), log=d / ("%s.log" % name), status=d / ("%s_status.json" % name),
                              cmd=[sys.executable, "-m", "fesolver.nlrun", str(cf), "--out", str(d)]))
        self.status.write()
        if items:
            self.status.log("%s: %d runs of the module, %d cached" % (pj.LAW_NAMES[law], len(items), len(points) - len(items)))
            launch(self.status, items, self.cal["fe"]["parallel"], cores)

    def module_curve(self, law, p):
        q = read_status(self.res / "module" / ("%s_nl_meta.json" % self.module_name(law, p)))
        if not q or not q.get("done"):
            return None
        return np.r_[0.0, q["curve"]["w"]], np.r_[0.0, q["curve"]["F"]]

    def run_time(self, law, points):
        """The sum of the computation times of the runs (cached ones included)."""
        t = 0.0
        for p in points:
            f = self.bend_path(law, *p)
            if f.exists():
                t += json.load(open(f)).get("dt_s") or 0.0
        return t

    # ---- the search -----------------------------------------------------------------------------------------------
    def residuals(self, laws, points, cores):
        """evaluate of the search: for each point the residual vector of each coupon or of the module per law, scaled so that
        the norm is the misfit (the rms over the mean's largest force); None for a point out of reach."""
        pts = [ts.key(y) for y in points]
        for l in laws:
            share = cores // len(laws) if len(laws) > 1 else cores
            if self.target == "coupons":
                self.bending(l, pts, cores=share)
            else:
                self.module_runs(l, pts, cores=share)
        out = []
        for p in pts:
            f_t, G_F, E_r = p; res = {}
            for l in laws:
                if not self.reachable(l, f_t, G_F):
                    res = None; break
                if self.target == "module":
                    c = self.module_curve(l, p)
                    if c is None or c[0][-1] < self.gmm[-1]:
                        res = None; break
                    res[l + ":M"] = (np.interp(self.gmm, *c) - self.Fm) / self.Fm.max() / np.sqrt(len(self.gmm))
                    self.status.case("module:%s:%g:%g:%.0f" % (l, f_t, G_F, E_r), write=False, misfit=dict(module=float(np.linalg.norm(res[l + ":M"]))))
                    continue
                f = self.bend_path(l, *p)
                if not f.exists():
                    res = None; break
                R = json.load(open(f)); w = np.r_[0.0, R["w_mm"]]
                if w[-1] < self.gm[-1]:
                    res = None; break
                g, Fm = self.tension_mean(E_r)
                F = self.A_c * np.r_[0.0, self.sigma_c(l, f_t, G_F, g[1:])] + self.A_f * E_r * g
                res[l + ":T"] = (F - Fm) / Fm.max() / np.sqrt(len(g))
                res[l + ":B"] = (np.interp(self.gm, w, np.r_[0.0, R["F_N"]]) - self.Fb) / self.Fb.max() / np.sqrt(len(self.gm))
                self.status.case("bend:%s:%g:%g:%.0f" % (l, f_t, G_F, E_r), write=False, misfit=dict(tension=float(np.linalg.norm(res[l + ":T"])), bending=float(np.linalg.norm(res[l + ":B"]))))
            out.append(res)
        self.status.write()
        return out

    def start(self):
        """The start of the search: the set of the section (fesolver.calib.section), or the one of the settings."""
        q = self.cal["search"]
        if q.get("start") == "section" and self.tests["tension"] and self.tests["bending"]:
            from .section import Section
            r = Section(self.dir).fit()
            self.status.log("section: f_t %.2f MPa, G_F %.2f N/mm, E_r %.0f GPa, misfit %.1f %% in %s" % (r["f_t"], r["G_F"], r["E_r"] / 1e3, 100 * max(r["rho_T"], r["rho_B"]), hms(r["dt_s"])))
            return {k: r[k] for k in ts.KEYS}
        return {k: float(q["start_set"][k]) for k in ts.KEYS}

    def find(self, laws, x0, cores, stage):
        """One set for the laws, from x0; a start out of M7's reach moves up in G_F, where M7 reaches."""
        q = self.cal["search"]; free = tuple(q["free"]); bounds = {k: tuple(map(float, q["bounds"][k])) for k in ts.KEYS}
        for k in ts.KEYS:
            if k not in free:
                bounds[k] = (float(x0[k]), float(x0[k]))
        st = self.status; name = stage.split(":")[0]; name = pj.LAW_NAMES.get(name, name)
        st.stage(stage, state="running")
        t0 = time.time(); x = dict(x0)
        for _ in range(6):
            try:
                xf, res, hist, n = ts.search(lambda pts: self.residuals(laws, pts, cores), x, free, bounds, delta=float(q["delta"]), max_iter=int(q["max_iter"]), log=lambda m: st.log("%s %s" % (name, m)),
                                             on_iter=lambda it, y, m: (self.iter.update({l: it + 1 for l in laws}), st.stage(stage, note="iteration %d, f_t %.2f, G_F %.2f, E_r %.0f, misfit %.2f %%" % ((it + 1,) + ts.key(y) + (100 * m,)))))
                break
            except ValueError as e:
                if "out of reach" not in str(e):
                    raise
                x["G_F"] = round(min(1.3 * x["G_F"], bounds["G_F"][1]), 2)
                st.log("%s: start out of reach, G_F to %.2f" % (name, x["G_F"]))
        else:
            raise RuntimeError("%s: no start within reach" % name)
        f_t, G_F, E_r = ts.key(xf)
        r = dict(law=stage.split(":")[0], f_t=f_t, G_F=G_F, E_r=E_r, E=self.E, f_c=self.f_c, history=hist, points=n, search_s=time.time() - t0)
        for l in laws:
            d = self.direct(l, f_t, G_F, E_r)
            r.setdefault("laws", {})[l] = dict(verified={k: d[k] for k in ("misfit", "eps_r_bending_at_fail", "run_s") if k in d})
            r.setdefault("curves", {})[l] = d
        if self.tests["tension"]:                                # the coupons in bending crushed: the strength of the rovings comes from the tension tests alone
            eu_T, eu_tests = self.eps_u_tension(E_r)
            r.update(eps_u=eu_T, eps_u_tension=eu_T, eps_u_tension_tests=eu_tests, f_ru=round(E_r * eu_T / 1.01, 1))
        else:
            r.update(eps_u=None, f_ru=float(self.spec.get("f_ru") or 1e6))
        st.log("%s found: f_t %.2f MPa, G_F %.2f N/mm, E_r %.0f GPa, f_ru %.1f MPa, %s, %d points in %s" % (name, f_t, G_F, E_r / 1e3, r["f_ru"], ", ".join(
            "%s %s" % (pj.LAW_NAMES[l], " and ".join("%.1f %%" % (100 * v) for v in r["laws"][l]["verified"]["misfit"].values())) for l in laws), n, hms(r["search_s"])))
        st.stage(stage, state="done", note="f_t %.2f, G_F %.2f, E_r %.0f, %d points" % (f_t, G_F, E_r, n))
        return r

    # ---- the runs of the found materials -------------------------------------------------------------------------
    def direct(self, law, f_t, G_F, E_r):
        """The runs of the set at (f_t, G_F, E_r): the misfits per coupon or module, the curves; on the coupons the largest
        warp strain at the failure deflection, the distance from rupture when the coupon crushes."""
        if self.target == "module":
            w, F = self.module_curve(law, (f_t, G_F, E_r))
            return dict(misfit=dict(module=float(np.sqrt(np.mean((np.interp(self.gmm, w, F) - self.Fm) ** 2)) / self.Fm.max())), module=dict(x=w.tolist(), F=F.tolist()),
                        run_s=(read_status(self.res / "module" / ("%s_nl_meta.json" % self.module_name(law, (f_t, G_F, E_r)))) or {}).get("seconds"))
        g, Fm = self.tension_mean(E_r)
        F = self.A_c * np.r_[0.0, self.sigma_c(law, f_t, G_F, g[1:])] + self.A_f * E_r * g
        R = json.load(open(self.bend_path(law, f_t, G_F, E_r))); w = np.r_[0.0, R["w_mm"]]; Fw = np.r_[0.0, R["F_N"]]
        return dict(misfit=dict(tension=float(np.sqrt(np.mean((F - Fm) ** 2)) / Fm.max()), bending=float(np.sqrt(np.mean((np.interp(self.gm, w, Fw) - self.Fb) ** 2)) / self.Fb.max())),
                    eps_r_bending_at_fail=float(np.interp(self.w_fail, w, np.r_[0.0, R["eps_r"]["max"]])), run_s=R.get("dt_s"),
                    tension=dict(x=g.tolist(), F=F.tolist()), bending=dict(x=w.tolist(), F=Fw.tolist()))

    # ---- the whole calibration -------------------------------------------------------------------------------------
    def stages(self):
        st = [dict(key="section:fit", label="start of the search", state="waiting")]
        st += [dict(key=l + ":search", label="%s alone · search" % pj.LAW_NAMES[l], state="waiting") for l in self.laws]
        if self.cal.get("common") and len(self.laws) == 2:
            st.append(dict(key="common:search", label="common to both · search", state="waiting"))
        return st

    def run(self):
        from concurrent.futures import ThreadPoolExecutor
        where = self.job or self.res
        self.status = Status(where / "status.json", self.stages()); t0 = time.time()
        st = self.status
        n = {k: len(v) for k, v in self.tests.items()}
        st.log("project %s, target %s: %d tension, %d bending and %d module tests, E %.0f MPa, f_c %.1f MPa" % (self.P["name"], self.target, n["tension"], n["bending"], n["module"], self.E, self.f_c))
        st.stage("section:fit", state="running"); x0 = self.start(); st.stage("section:fit", state="done", note="f_t %.2f, G_F %.2f, E_r %.0f" % (x0["f_t"], x0["G_F"], x0["E_r"]))
        cores = int(self.cal["fe"]["parallel"])
        with ThreadPoolExecutor(max_workers=max(1, len(self.laws))) as tp:                  # each law alone at once, on its share of the cores
            futs = {l: tp.submit(self.find, (l,), x0, cores // len(self.laws), l + ":search") for l in self.laws}
            best = {l: f.result() for l, f in futs.items()}
        t_own = time.time() - t0
        common = None
        if self.cal.get("common") and len(self.laws) == 2:
            xc = {k: 0.5 * (best["m7"][k] + best["c2"][k]) for k in ts.KEYS}
            common = self.find(tuple(self.laws), xc, cores, "common:search")
        R = self.report(best, common, time.time() - t0)
        if self.job:
            (self.job / "result.json").write_text(json.dumps(R), encoding="utf-8")
        if self.target == "coupons":                                                         # the latest calibration on the coupons, for the FE runs and the section
            (self.res / "calibration.json").write_text(json.dumps(R), encoding="utf-8")
            (self.res / "materials.json").write_text(json.dumps(R["materials"], indent=1), encoding="utf-8")
        st.d["state"] = "done"; st.log("calibration done in %s (each law alone %s)" % (hms(time.time() - t0), hms(t_own)))
        return R

    def report(self, best, common, dt):
        """The result of the job: the input sets, their misfits run directly, the curves, the paths of the searches, the
        crushing of the bending coupons."""
        sets, mats, curves = [], {}, {}
        for key, q, label in [(l, best[l], "%s alone" % pj.LAW_NAMES[l]) for l in self.laws] + ([("common", common, "common")] if common else []):
            sets.append(dict(key=key, label=label, f_t=q["f_t"], G_F=q["G_F"], E_r=q["E_r"], f_ru=q["f_ru"], eps_u=q["eps_u"], points=q["points"], search_s=q["search_s"],
                             misfit={l: v["verified"]["misfit"] for l, v in q["laws"].items()}))
            for l in q["laws"]:
                s_ = "own" if key != "common" else "common"
                mats["%s/%s" % (l, s_)] = dict(law=l, set=s_, E=self.E, nu=self.nu, f_t=q["f_t"], f_c=self.f_c, G_F=q["G_F"], E_r=q["E_r"], f_ru=q["f_ru"])
                curves["%s/%s" % (l, s_)] = q["curves"][l]
        means, crushing = {}, None
        if self.target == "module":
            means["module"] = dict(x=self.gmm.tolist(), F=self.Fm.tolist())
        else:
            g, Fm = self.tension_mean(best[self.laws[0]]["E_r"])
            means.update(tension=dict(x=g.tolist(), F=Fm.tolist()), bending=dict(x=self.gm.tolist(), F=self.Fb.tolist()))
            from .section import Section
            crushing = Section(self.dir).crushing(best[self.laws[0]]["E_r"])
            for k, c in curves.items():                                                       # where the FE force reaches the force of the crushing, and the rovings there
                w, F = np.asarray(c["bending"]["x"]), np.maximum.accumulate(np.asarray(c["bending"]["F"]))
                c["w_crush"] = float(np.interp(crushing["F_cr"], F, w)) if F[-1] >= crushing["F_cr"] else None
        tests = {k: dict(labels=self.labels[k], curves=[dict(zip(("x", "F"), pj.ex.decimate(x, F, 400))) for x, F, _ in self.tests[k]]) for k in self.tests}
        out = dict(project=self.P["name"], kind="calibration", target=self.target, job=self.job.name if self.job else None, finished=time.time(), dt_s=dt, inputs=dict(concrete=self.P["concrete"], specimens=self.P["specimens"]),
                   sets=sets, materials=mats, curves=curves, means=means, tests=tests, maps={}, crushing=crushing, paths={**{l: best[l]["history"] for l in best}, **({"common": common["history"]} if common else {})},
                   stages=self.status.d["stages"] if self.status else [], l_e=float(self.module.get("mesh_size", 0)) if self.target == "module" else self.geo["l_e"])
        if self.tests["bending"]:
            out["w_fail"] = self.w_fail
        return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="the calibration of a project folder")
    ap.add_argument("folder"); ap.add_argument("--recalculate", action="store_true")
    a = ap.parse_args(argv)
    Engine(a.folder, a.recalculate).run()


if __name__ == "__main__":
    main()
