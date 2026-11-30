"""The jobs of a project: a calibration or a mesh convergence, on the coupons or on a module. Each job builds its cases, runs
them and keeps everything in calibration/<project>/job_calibration/<job>/:

    job.json      what the job is: kind, target, the settings when it was built, the model of the Simulation for a module
    status.json   the state, the stages, every case with its state and percent, the log
    result.json   the input sets or the rows of the mesh study, when it is done
    job.log       the output of its process

python -m fesolver.calib.jobs <job folder> runs one; the page starts it (create, start) and follows status.json. The runs
stay in the project's cache (results/), so a job reads what an earlier job computed. Mesh convergence (MeshJob): one material
on the element sizes, the rupture off, both laws equivalent at the bands of each mesh; the rows give the misfit against the
tests where there are any, the change against the finest mesh and, on the bending coupon, the strain of the compressed
face."""
from __future__ import annotations

import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import mesh as me
from . import project as pj
from .engine import OUT, SOLVER, Engine, Status, geometry, hms, launch, mc, read_status

DIR = "job_calibration"
CONVERGED = 0.02                                               # a mesh within 2 % of the finest counts as converged


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def root(folder):
    return Path(folder) / DIR


def _ensure(folder):
    """The folder of the jobs, with the stored mesh test of 30 Oct 2026 as its first job on the WB2.0 coupon."""
    d = root(folder)
    if d.exists():
        return d
    d.mkdir(parents=True)
    r = me.stored(folder)
    if r:
        j = d / "job_000"; j.mkdir()
        (j / "job.json").write_text(json.dumps(dict(id="job_000", name="stored mesh test of 30 Oct 2026", kind="mesh", target="coupons", created=time.time())), encoding="utf-8")
        (j / "result.json").write_text(json.dumps(r), encoding="utf-8")
        (j / "status.json").write_text(json.dumps(dict(state="done", stages=[], cases=[], log=[], elapsed_s=sum(q.get("dt_s") or 0 for s in r["studies"] for q in s["rows"]))), encoding="utf-8")
    return d


def _progress(st):
    """Cases and percent of a status: the mean percent of the cases so far, 100 when the job is done."""
    cases = [c for c in st.get("cases", []) if c.get("state") != "out of reach"]
    if st.get("state") == "done":
        return len(cases), len(cases), 100.0
    n = len(cases)
    return sum(c.get("state") == "done" for c in cases), n, (sum(float(c.get("percent") or 0.0) for c in cases) / n if n else 0.0)


def status_of(job):
    """The status of a job; a running one whose process is gone counts as interrupted, its running cases as stopped."""
    st = read_status(job / "status.json")
    pid_f = job / "run.pid"; pid = pid_f.read_text().strip() if pid_f.exists() else None
    if st is None:
        if pid and alive(pid):
            return dict(state="starting", stages=[], cases=[], log=[])
        lf = job / "job.log"
        return dict(state="failed", stages=[], cases=[], error="the job stopped before it started", log=lf.read_text(errors="replace").splitlines()[-30:] if lf.exists() else [])
    if st.get("state") == "running" and not alive(pid):
        st["state"] = "interrupted"
        for c in st.get("cases", []):
            if c.get("state") in ("running", "queued"):
                c["state"] = "stopped"
    return st


def listing(folder):
    out = []
    for j in sorted(_ensure(folder).iterdir(), key=lambda p: p.name, reverse=True):
        f = j / "job.json"
        if not f.exists():
            continue
        q = json.loads(f.read_text(encoding="utf-8")); st = status_of(j); done, n, pct = _progress(st)
        out.append(dict(id=q["id"], name=q.get("name") or q["id"], kind=q["kind"], target=q["target"], created=q.get("created"), state=st.get("state"), error=st.get("error"), elapsed_s=st.get("elapsed_s"),
                        done=done, cases=n, percent=pct, running=[c.get("id") for c in st.get("cases", []) if c.get("state") == "running"], law=(q.get("material") or {}).get("law"), result=(j / "result.json").exists()))
    return out


def detail(folder, jid):
    j = root(folder) / jid
    if not (j / "job.json").exists():
        raise FileNotFoundError(jid)
    q = json.loads((j / "job.json").read_text(encoding="utf-8")); q.pop("module_case", None) if False else None
    st = status_of(j); done, n, pct = _progress(st); st.update(done=done, n_cases=n, percent=pct, now=time.time())
    r = j / "result.json"
    return dict(job=q, status=st, result=json.loads(r.read_text(encoding="utf-8")) if r.exists() else None)


def curves(folder, jid):
    """The curves of the cases of a job so far, a finished run from its file, a running one from its status."""
    folder = Path(folder); j = root(folder) / jid; st = status_of(j); out = []
    for c in st.get("cases", []):
        if c.get("kind") == "fit":
            continue
        q = None
        if c["id"].startswith("bend:"):
            law, name = c["run"].split("/")
            f = folder / "results" / law / "bend" / (name + ".json"); sf = f.with_suffix(".status.json")
            if f.exists():
                R = read_status(f) or {}; q = dict(x=[0.0] + R.get("w_mm", []), F=[0.0] + R.get("F_N", []))
            elif sf.exists():
                R = read_status(sf) or {}; q = dict(x=[0.0] + R.get("w", []), F=[0.0] + R.get("F", []))
        elif c.get("meta"):
            R = read_status(folder / c["meta"]) or {}
            if R.get("curve"):
                q = dict(x=[0.0] + R["curve"]["w"], F=[0.0] + R["curve"]["F"])
        elif c["id"].startswith("module:"):
            R = _module_meta(folder, json.loads((j / "job.json").read_text(encoding="utf-8")), c)
            if R and R.get("curve"):
                q = dict(x=[0.0] + R["curve"]["w"], F=[0.0] + R["curve"]["F"])
        elif c.get("file"):
            f = folder / c["file"]
            R = read_status(f) or read_status(f.with_suffix(".status.json")) or {}
            q = dict(x=[0.0] + R.get("w_mm", R.get("w", [])), F=[0.0] + R.get("F_N", R.get("F", [])))
        if q and len(q["x"]) > 1:
            out.append(dict(id=c["id"], n=c["n"], law=c.get("law"), label=c.get("label"), target=c.get("target"), state=c.get("state"), f_t=c.get("f_t"), G_F=c.get("G_F"), E_r=c.get("E_r"), l_e=c.get("l_e"), **q))
    return out


def _module_meta(folder, spec, c):
    """The stored curve of a case of a calibration on the module."""
    eng = Engine.__new__(Engine); eng.spec = spec; eng.module = spec["module_case"]; eng.E = float(spec["concrete"]["E"]); eng.f_c = float(spec["concrete"]["f_c"]); eng.nu = float(spec["concrete"]["nu"])
    return read_status(Path(folder) / "results" / "module" / ("%s_nl_meta.json" % eng.module_name(c["law"], (c["f_t"], c["G_F"], c["E_r"]))))


def create(folder, body):
    """A new job from the page: {kind: calibration | mesh, target: coupons | module, name, module_case, material, sizes,
    calibration, recalculate, f_ru}; checked here, so that a job that cannot run is refused before it is built."""
    folder = Path(folder); d = _ensure(folder)
    for q in listing(folder):
        if q["state"] in ("running", "starting"):
            raise ValueError("%s of this project is running: wait for it or stop it" % q["id"])
    kind, target = body.get("kind", "calibration"), body.get("target", "coupons")
    P = pj.load(folder); sc = pj.scan(folder, P)
    if target == "module":
        c = body.get("module_case") or {}
        if not c.get("supports") or not [e for e in c.get("loads", []) if e["type"] == "displacement"]:
            raise ValueError("the model of the Simulation needs supports and one imposed displacement: its run is the case of this job")
    if kind == "calibration":
        need = ("tension", "bending") if target == "coupons" else ("module",)
        for k in need:
            if not sc[k]["n"]:
                raise ValueError("no %s test included: put the files into tests/%s/" % (k, k))
        cal = copy.deepcopy(P["calibration"]); pj._merge(cal, body.get("calibration") or {})
        if not (cal["laws"].get("m7") or cal["laws"].get("c2")):
            raise ValueError("no material law is switched on")
        if not cal["search"]["free"]:
            raise ValueError("no parameter is searched")
    else:
        if not body.get("sizes"):
            raise ValueError("give the element sizes")
        if not body.get("material"):
            raise ValueError("choose the material of the study")
        cal = copy.deepcopy(P["calibration"])
    ns = [int(p.name[4:]) for p in d.iterdir() if p.name.startswith("job_") and p.name[4:].isdigit()]
    jid = "job_%03d" % (max(ns, default=0) + 1)
    j = d / jid; j.mkdir()
    label = {"calibration": "calibration", "mesh": "mesh convergence"}[kind] + (" on the coupons" if target == "coupons" else " on the module")
    spec = dict(id=jid, name=body.get("name") or label, kind=kind, target=target, created=time.time(), calibration=cal, concrete=P["concrete"], recalculate=bool(body.get("recalculate")))
    for k in ("module_case", "material", "sizes", "f_ru"):
        if body.get(k) is not None:
            spec[k] = body[k]
    (j / "job.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return j


def start(job):
    """The process of the job, in its own session, so that it outlives a reload and can be stopped as a whole."""
    log = open(job / "job.log", "w")
    p = subprocess.Popen([sys.executable, "-m", "fesolver.calib.jobs", str(job)], cwd=SOLVER, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1"))
    (job / "run.pid").write_text(str(p.pid))
    return p


def stop(job):
    """Stop the process of the job and its runs; the finished runs stay in the cache."""
    pid_f = job / "run.pid"; pid = pid_f.read_text().strip() if pid_f.exists() else None
    if pid and alive(pid):
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
        except OSError:
            pass
    st = read_status(job / "status.json")
    if st:
        st["state"] = "stopped"
        for c in st.get("cases", []):
            if c.get("state") in ("running", "queued"):
                c["state"] = "stopped"
        (job / "status.json").write_text(json.dumps(st), encoding="utf-8")


def remove(folder, jid):
    """The job goes to job_calibration/_removed/, its runs stay in the cache."""
    j = root(folder) / jid; bin_ = root(folder) / "_removed"; bin_.mkdir(exist_ok=True)
    t = bin_ / ("%s_%d" % (jid, int(time.time())))
    shutil.move(str(j), str(t))


class MeshJob:
    def __init__(self, folder, job):
        self.dir, self.job = Path(folder).resolve(), Path(job).resolve()
        self.spec = json.loads((self.job / "job.json").read_text(encoding="utf-8")); self.P = pj.load(self.dir)
        self.target = self.spec["target"]; self.m = self.spec["material"]; self.sizes = sorted((float(v) for v in self.spec["sizes"]), reverse=True)
        C = self.P["concrete"]; self.E, self.f_c, self.nu = float(C["E"]), float(C["f_c"]), float(C["nu"])
        self.cal = self.spec.get("calibration") or self.P["calibration"]; self.recalc = bool(self.spec.get("recalculate"))
        self.law = self.m["law"]; self.f_t, self.G_F, self.E_r = float(self.m["f_t"]), float(self.m["G_F"]), float(self.m["E_r"])
        self.res = self.dir / "results" / "mesh"; self.res.mkdir(parents=True, exist_ok=True)
        sc = pj.scan(self.dir, self.P); key = "bending" if self.target == "coupons" else "module"; a = sc[key].get("mean")
        self.mean = (np.asarray(a["x"]), np.asarray(a["F"])) if a else None
        self.w_fail = float(sc["bending"]["stats"]["x_peak"]["mean"]) if sc["bending"].get("stats") else None
        self.parallel = int(self.cal["fe"]["parallel"])

    def run(self):
        self.status = st = Status(self.job / "status.json", [dict(key="fits", label="constants of the law at the bands of each mesh", state="waiting"), dict(key="runs", label="the runs", state="waiting")])
        t0 = time.time()
        st.log("mesh convergence on the %s: %s, f_t %g, G_F %g, E_r %.0f, element sizes %s mm" % ("bending coupon" if self.target == "coupons" else "module", pj.LAW_NAMES[self.law], self.f_t, self.G_F, self.E_r, ", ".join("%g" % v for v in self.sizes)))
        st.stage("fits", state="running")
        rows = self.coupons() if self.target == "coupons" else self.module()
        res = self.report(rows, time.time() - t0)
        for r in res["studies"][0]["rows"]:
            if r.get("misfit") is not None:
                st.case("mesh:%g" % r["l_e"], write=False, misfit={"coupon" if self.target == "coupons" else "module": r["misfit"]})
        (self.job / "result.json").write_text(json.dumps(res), encoding="utf-8")
        st.d["state"] = "done"; st.log("mesh convergence done in %s" % hms(time.time() - t0))

    # ---- the coupon --------------------------------------------------------------------------------------------------
    def coupons(self):
        st = self.status; w_max = float(self.cal["fe"]["w_max"]); items, files = [], []
        for l_e in self.sizes:
            geo = self.res / ("geo_le%g.json" % l_e); geo.write_text(json.dumps(dict(geometry(self.P), l_e=l_e)))
            out = self.res / ("bend_%s_ft%g_Gf%g_Er%.0f_le%g.json" % (self.law, self.f_t, self.G_F, self.E_r, l_e)); files.append((l_e, out))
            cid = "mesh:%g" % l_e; base = dict(kind="fe", target="bending coupon", law=self.law, f_t=self.f_t, G_F=self.G_F, E_r=self.E_r, l_e=l_e, file=str(out.relative_to(self.dir)))
            if out.exists() and not self.recalc:
                st.case(cid, state="done", percent=100.0, cached=True, dt_s=json.loads(out.read_text()).get("dt_s"), **base); continue
            st.case(cid, **base)
            band = json.loads(subprocess.run([sys.executable, str(OUT / "run_bending.py"), "1.0", "40", "30", "%g" % w_max, "iter", "10", "band.json", "4", "geo=%s" % geo, "bandonly"], cwd=SOLVER, capture_output=True, text=True).stdout.strip().splitlines()[-1])
            st.case(cid, elements=None, note="fitting the constants at the bands %s mm" % ", ".join("%g" % v for v in band["knots"]))
            mc.prepare(mc.mesh_args(self.E, self.f_t, self.f_c, self.G_F, self.law, band["knots"]), min(9, self.parallel))
            s_ = out.with_suffix(".status.json")
            items.append(dict(id=cid, label="element size %g mm" % l_e, log=out.with_suffix(".log"), status=s_,
                              cmd=[sys.executable, str(OUT / "run_bending.py"), "1.0", "40", "30", "%g" % w_max, "iter", "10", str(out), "4", "implicit", "mat=%sid" % self.law, "steps=fine", "rstrain", "snap",
                                   "Er=%r" % self.E_r, "fru=1e6", "ft=%r" % self.f_t, "Gf=%r" % self.G_F, "fc=%r" % self.f_c, "E=%r" % self.E, "geo=%s" % geo, "status=%s" % s_, "equiv"]))
        st.stage("fits", state="done"); st.stage("runs", state="running", done=len(self.sizes) - len(items), total=len(self.sizes))
        if items:
            launch(st, items, self.parallel, self.parallel)
        st.stage("runs", state="done", done=len(self.sizes))
        return [me.row(f, l_e, self.mean, self.w_fail) for l_e, f in files if f.exists()]

    # ---- the module --------------------------------------------------------------------------------------------------
    def module(self):
        st = self.status; c0 = self.spec["module_case"]; M = c0.get("material") or {}; A = c0.get("analysis") or {}; items, files = [], []
        for l_e in self.sizes:
            name = "%s_%s_ft%g_Gf%g_Er%.0f_le%g" % (self.job.name, self.law, self.f_t, self.G_F, self.E_r, l_e)
            an = dict(law=self.law, E=self.E, nu=self.nu, f_t=self.f_t, f_c=self.f_c, G_F=self.G_F, E_r=self.E_r, f_ru=1e6, A_warp=float(M.get("A_warp", 1.85)), A_weft=float(M.get("A_weft", 0.67)),
                      n_steps=int(A.get("n_steps", 30)), tol=float(A.get("tol", 0.05)), max_iter=int(A.get("max_iter", 40)), piece=float(A.get("piece", 10.0)), rupture=False, light=True)
            case = dict(c0, name=name, mesh_size=l_e, analysis=an); cf = self.res / ("%s_input.json" % name); cf.write_text(json.dumps(case))
            meta = self.res / ("%s_nl_meta.json" % name); files.append((l_e, meta)); cid = "mesh:%g" % l_e
            st.case(cid, kind="fe", target="module", law=self.law, f_t=self.f_t, G_F=self.G_F, E_r=self.E_r, l_e=l_e, meta=str(meta.relative_to(self.dir)))
            out = subprocess.run([sys.executable, "-m", "fesolver.nlrun", str(cf), "--bands"], cwd=SOLVER, capture_output=True, text=True)
            if out.returncode:
                raise RuntimeError("the mesh at %g mm: %s" % (l_e, out.stderr.strip()[-300:]))
            band = json.loads(out.stdout.strip().splitlines()[-1])
            st.case(cid, elements=band["tets"], note="fitting the constants at the bands %s mm" % ", ".join("%g" % v for v in band["knots"]))
            mc.prepare(mc.mesh_args(self.E, self.f_t, self.f_c, self.G_F, self.law, band["knots"]), min(9, self.parallel))
            items.append(dict(id=cid, label="module at %g mm" % l_e, log=self.res / ("%s.log" % name), status=self.res / ("%s_status.json" % name), cmd=[sys.executable, "-m", "fesolver.nlrun", str(cf), "--out", str(self.res)]))
        st.stage("fits", state="done"); st.stage("runs", state="running", done=0, total=len(self.sizes))
        launch(st, items, self.parallel, self.parallel)
        st.stage("runs", state="done", done=len(self.sizes))
        return [me.row_module(f, l_e, self.mean) for l_e, f in files if f.exists() and (read_status(f) or {}).get("done")]

    def report(self, rows, dt):
        """The rows with their change against the finest mesh, and the coarsest mesh within CONVERGED of it, None when no coarser
        mesh is."""
        rows = sorted(rows, key=lambda r: -r["l_e"])
        if rows:
            w0, F0 = np.asarray(rows[-1]["w"]), np.asarray(rows[-1]["F"])
            for r in rows:
                w, F = np.asarray(r["w"]), np.asarray(r["F"]); g = np.linspace(0.0, min(w[-1], w0[-1]), 200)
                r["change"] = float(np.sqrt(np.mean((np.interp(g, w, F) - np.interp(g, w0, F0)) ** 2)) / max(np.max(F0), 1e-30))
            conv = next((r["l_e"] for r in rows[:-1] if r["change"] <= CONVERGED), None)    # the finest proves nothing about itself
        else:
            conv = None
        return dict(kind="mesh", target=self.target, finished=time.time(), dt_s=dt, converged=conv, tol=CONVERGED, mean=dict(x=self.mean[0].tolist(), F=self.mean[1].tolist()) if self.mean is not None else None,
                    current=float(self.P["calibration"]["fe"]["mesh"]), material=self.m, studies=[dict(label="%s · f_t %.2f, G_F %.2f, E_r %.0f" % (pj.LAW_NAMES[self.law], self.f_t, self.G_F, self.E_r / 1e3), law=self.law, rows=rows)])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    job = Path(argv[0]).resolve(); spec = json.loads((job / "job.json").read_text(encoding="utf-8")); folder = job.parents[1]
    run = None
    try:
        if spec["kind"] == "calibration":
            run = Engine(folder, bool(spec.get("recalculate")), job=job)
        else:
            run = MeshJob(folder, job)
        run.run()
    except Exception as e:
        import traceback
        st = getattr(run, "status", None)
        if st:
            st.d.update(state="failed", error="%s: %s" % (type(e).__name__, e)); st.log(traceback.format_exc()[-1500:])
        else:
            (job / "status.json").write_text(json.dumps(dict(state="failed", error="%s: %s" % (type(e).__name__, e), stages=[], cases=[], log=traceback.format_exc().splitlines()[-20:])), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
