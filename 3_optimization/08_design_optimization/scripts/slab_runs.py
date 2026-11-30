"""slab_runs - the searches of the page, each kept with its inputs so that it can be opened, run again or removed (user, 2026-11-09).

    output/Slab_Comparison/runs/<id>/run.json            inputs, method, state, progress, time, the best design once opened
                                    family.csv, family_w.npy, family_search.json, family.csv.log    what the search writes

A run is a process (slab_guided.py or slab_pareto.py) with SLAB_FLOOR = its inputs and SLAB_FAMILY = its archive, so it writes into its own
folder and never over another run. One run at a time, the others wait in the queue: the search uses every core. A thread of this process
starts the next run of the queue and reads the progress, so the queue goes on with the page closed. A run is done when its search wrote
family_search.json. The searches stored before the list (family<floor>.csv beside runs/) are listed too, to be opened only.
"""
import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import slab_capacity as sc
import slab_inputs
import slab_lca

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(sc.OUTPUT_DIR, "runs")
SCRIPTS = dict(guided=["slab_guided.py"], nsga=["slab_pareto.py"], ga=["slab_single.py", "ga"], sa=["slab_single.py", "sa"])
METHODS = dict(guided="guided", nsga="NSGA-II", ga="GA", sa="SA")
STORED = "stored"              # the id prefix of a search stored before the list
NAMES = "names.json"           # the names of the stored searches, which have no run.json (user, 2026-11-15)
HIDDEN = "hidden.json"         # stored searches taken off the list, their files kept (user, 2026-11-15)
ARCHIVE = os.path.join(sc.OUTPUT_DIR, "runs_archive")   # runs taken off the list by archive(), moved, not erased
class _Lock:
    """The lock of the list, for the threads of this process and for every other process that runs the queue (the page server and a notebook
    kernel each run one): a thread lock with an exclusive lock on a file of the runs folder, so that two queues never start the same run."""

    def __init__(self):
        self._r, self._depth, self._fh = threading.RLock(), 0, None

    def __enter__(self):
        self._r.acquire()
        self._depth += 1
        if self._depth == 1:
            try:
                import fcntl
                os.makedirs(ROOT, exist_ok=True)
                self._fh = open(os.path.join(ROOT, ".queue.lock"), "a")
                fcntl.flock(self._fh, fcntl.LOCK_EX)
            except ImportError:                               # Windows: one process only
                self._fh = None
        return self

    def __exit__(self, *exc):
        self._depth -= 1
        if self._depth == 0 and self._fh is not None:
            self._fh.close()                                  # closing the file releases its lock
            self._fh = None
        self._r.release()
        return False


_LOCK = _Lock()
_PROCS = {}                    # id -> (Popen, log file) of the runs this process started
_THREAD = []


def folder(rid):
    return os.path.join(ROOT, rid)


def family(rid):
    """The archive of a run, the file that slab_report reads when the run is open."""
    if rid.startswith(STORED):
        return os.path.join(sc.OUTPUT_DIR, f"family{rid[len(STORED):]}.csv")
    return os.path.join(folder(rid), "family.csv")


def _read(rid):
    try:
        with open(os.path.join(folder(rid), "run.json"), encoding="utf8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write(run):
    os.makedirs(folder(run["id"]), exist_ok=True)
    path = os.path.join(folder(run["id"]), "run.json")
    with open(path + ".tmp", "w", encoding="utf8") as fh:
        json.dump(run, fh, indent=1)
    os.replace(path + ".tmp", path)


def _alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def _hms(t):
    t = int(round(t or 0))
    return f"{t // 3600}h{t % 3600 // 60:02d}m{t % 60:02d}s"


def changes(values):
    """The inputs of a run that differ from the defaults, as name = value, the coefficients of lca_model.yaml included."""
    out = []
    for k, v in slab_inputs.DEFAULTS.items():
        if k == "lca" or k not in values:
            continue
        w = values[k]
        if isinstance(v, str) or isinstance(w, str):
            if str(w) != str(v):
                out.append(f"{k} = {w}")
        elif abs(float(w) - float(v)) > 1e-9:
            out.append(f"{k} = {float(w):g}")
    model = slab_lca.load_model()
    for key, w in sorted((values.get("lca") or {}).items()):
        a, b, c = key.split(".")
        if abs(float(model[a][b][c]) - float(w)) > 1e-9:
            out.append(f"{b} = {float(w):g}")
    return out


def auto_name(values, method, label=None, stored=False, with_method=False):
    """The name a run gets when it is made: floor, reinforcement, the module limits when they are not the defaults (user, 2026-11-15). The method
    is not in the name since 2026-11-16, its row shows it in the selection; with_method gives the earlier names, to rename them."""
    v = dict(slab_inputs.DEFAULTS, **values)
    lx, ly = float(v["L_x"]) / 1000.0, float(v["L_y"]) / 1000.0
    parts = [f"{lx:g} m" if lx == ly else f"{lx:g} x {ly:g} m", str(v.get("reinforcement", "tailored"))] + ([METHODS.get(method, method)] if with_method else [])
    study = (label or "").startswith("size study")          # the size study keeps one module limit, 1200 x 1200 x 250, for every run
    lim = [float(v[k]) for k in ("lm_x", "lm_y", "lm_z")]
    if not study and any(abs(a - float(slab_inputs.DEFAULTS[k])) > 1e-9 for a, k in zip(lim, ("lm_x", "lm_y", "lm_z"))):
        parts.append("modules {:g} x {:g} x {:g}".format(*lim))
    if stored:
        parts.append("first search")
    text = ", ".join(parts)
    return ("Size study " + text) if study else text[0].upper() + text[1:]


def _stored_names():
    try:
        with open(os.path.join(ROOT, NAMES), encoding="utf8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def name(r):
    """The name of a run as the page shows it: the one given, else the one made from its inputs."""
    if r.get("stored"):
        return _stored_names().get(r["id"]) or auto_name(r["values"], r["method"], stored=True)
    return r.get("name") or auto_name(r["values"], r["method"], r.get("label"))


def _unique(text, skip=None):
    taken = {name(r) for r in _all() if r["id"] != skip}
    out, k = text, 1
    while out in taken:
        k += 1
        out = f"{text} ({k})"
    return out


def rename(rid, text):
    """A new name for a run; an empty name gives back the one made from its inputs."""
    text = " ".join(str(text or "").split())
    with _LOCK:
        if rid.startswith(STORED):
            names = _stored_names()
            if text:
                names[rid] = _unique(text, rid)
            else:
                names.pop(rid, None)
            os.makedirs(ROOT, exist_ok=True)
            with open(os.path.join(ROOT, NAMES), "w", encoding="utf8") as fh:
                json.dump(names, fh, indent=1, ensure_ascii=False)
            return get(rid)
        run = _read(rid)
        if run is None:
            return None
        run["name"] = _unique(text or auto_name(run["values"], run["method"], run.get("label")), rid)
        _write(run)
        return run


def name_all():
    """Every run in runs/ without a name gets the one made from its inputs, kept in its run.json."""
    for r in _all():
        if not r.get("stored") and not r.get("name"):
            rename(r["id"], "")


def _all():
    rr = [r for r in (_read(d) for d in (os.listdir(ROOT) if os.path.isdir(ROOT) else []) if os.path.isdir(folder(d))) if r]
    return rr + _stored()


def create(values, method="guided", state="saved"):
    """A new run with the full inputs it searches with, saved (to run later) or queued."""
    with _LOCK:
        rid = time.strftime("%Y%m%d_%H%M%S")
        k = 1
        while os.path.exists(folder(rid)):
            k += 1
            rid = time.strftime("%Y%m%d_%H%M%S") + f"_{k}"
        method = method if method in SCRIPTS else "guided"
        run = dict(id=rid, name=_unique(auto_name(values, method)), method=method, values=copy.deepcopy(values), state=state, created=time.time(),
                   started=None, seconds=None, n=0, N=0, pid=None, error=None, best=None)
        _write(run)
    if state == "queued":
        _ensure_thread()
    return run


def queue(rid):
    """Run it (again): into the queue, started when no other run is going. A run done before is searched anew, its archive kept with its date."""
    with _LOCK:
        run = _read(rid)
        if run is None or run["state"] in ("queued", "running"):
            return run
        run.update(state="queued", error=None, best=None, n=0, N=0)
        _write(run)
    _ensure_thread()
    return run


def stop(rid):
    with _LOCK:
        run = _read(rid)
        if run is None:
            return None
        if run["state"] == "running" and _alive(run.get("pid")):
            try:
                os.killpg(int(run["pid"]), signal.SIGTERM)       # the search and its pool of workers
            except OSError:
                pass
        if run["state"] in ("running", "queued"):
            run.update(state="stopped", seconds=(time.time() - run["started"]) if run.get("started") else None)
            _write(run)
        _PROCS.pop(rid, None)
        return run


def delete(rid):
    if rid.startswith(STORED):                         # a stored search is only taken off the list, its files stay
        return hide(rid)
    stop(rid)
    with _LOCK:
        shutil.rmtree(folder(rid), ignore_errors=True)


def remember_best(rid, best):
    """The best design of a run as the page found it when it opened the run, for the list."""
    with _LOCK:
        run = _read(rid)
        if run is not None and best != run.get("best"):
            run["best"] = best
            _write(run)


def _summary_best(rid, compute=False):
    """The least-carbon admissible design of a run from its comparison summary; computed when asked, else only read when it is stored."""
    try:
        import slab_compare
        if compute:
            d = slab_compare.summary(rid)
        else:
            c = slab_compare.cache_path(rid)
            if not os.path.exists(c) or os.path.getmtime(c) < os.path.getmtime(family(rid)):
                return None
            with open(c) as fh:
                d = json.load(fh)
        b = min(d["front"], key=lambda f: f["gwp"])
        g = lambda v: f"{round(float(v), 1):g}"                # noqa: E731, the archive keeps float noise (70.0001)
        return dict(gwp=b["gwp"], text=f"{b['n_x']:.0f} x {b['n_y']:.0f}, L_z {g(b['L_z'])}, h {g(b['h'])}, e_x {g(b['e_x'])}, n_E {b['n_E']:.0f}")
    except Exception:                                          # the list stays without it
        return None


def _start(run):
    path = family(run["id"])
    env = dict(os.environ, SLAB_FLOOR=json.dumps(run["values"]), SLAB_FAMILY=path)
    for f in (path[:-4] + "_search.json", path + ".progress"):
        if os.path.exists(f):
            os.remove(f)
    log = open(path + ".log", "w")
    p = subprocess.Popen([sys.executable, os.path.join(HERE, SCRIPTS[run["method"]][0]), *SCRIPTS[run["method"]][1:]], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, start_new_session=True)
    _PROCS[run["id"]] = (p, log)
    run.update(state="running", pid=p.pid, started=time.time(), seconds=None, n=0, N=0)
    _write(run)


def _finish(run, code=None):
    path = family(run["id"])
    run["seconds"] = time.time() - (run.get("started") or time.time())
    if os.path.exists(path[:-4] + "_search.json") and code in (None, 0):
        run["state"] = "done"
        run["ran"] = run["method"]                            # the method of the stored designs
        with open(path[:-4] + "_search.json") as fh:
            info = json.load(fh)
        run["seconds"] = info.get("seconds", run["seconds"])
        run["n_mk"] = info.get("n_mk")
        if not os.path.exists(path):
            run["error"] = "no design evaluated: no grid n_x x n_y between the least that the module limits allow and the largest of the inputs" if not info.get("grids") else "no design evaluated"
        if info.get("best"):                                  # the guided search, GA and SA keep the best of every grid
            b = info["best"][0]
            run["best"] = dict(gwp=b["gwp"], text=f"{b['n_x']} x {b['n_y']}, L_z {b['L_z']:g}, h {b['h']:g}, e_x {b['e_x']:g}, n_E {b['n_E']}")
        elif os.path.exists(path):                            # NSGA-II keeps no best: the least-carbon admissible design of its summary
            run["best"] = _summary_best(run["id"], compute=True)
    else:
        run["state"] = "failed"
        try:
            with open(path + ".log") as fh:
                run["error"] = fh.read()[-600:] or f"exit code {code}"
        except OSError:
            run["error"] = f"exit code {code}"
    _write(run)


def tick():
    """Reads the progress of the running run, closes it when its process ended and starts the next of the queue."""
    with _LOCK:
        runs = [r for r in (_read(d) for d in (os.listdir(ROOT) if os.path.isdir(ROOT) else []) if os.path.isdir(folder(d))) if r]
        going = False
        for run in runs:
            if run["state"] != "running":
                continue
            p = _PROCS.get(run["id"])
            code = p[0].poll() if p is not None else (None if _alive(run.get("pid")) else 0)
            if code is None:
                prog = family(run["id"]) + ".progress"
                try:
                    with open(prog) as fh:
                        n, N = map(int, fh.read().split())
                    if (n, N) != (run["n"], run["N"]):
                        run.update(n=n, N=N)
                        _write(run)
                except (OSError, ValueError):
                    pass
                going = True
            else:
                if p is not None:
                    p[1].close()
                _PROCS.pop(run["id"], None)
                _finish(run, code)
        if not going:
            waiting = sorted((r for r in runs if r["state"] == "queued"), key=lambda r: r["created"])
            if waiting:
                _start(waiting[0])
                going = True
        return going or any(r["state"] == "queued" for r in runs)


def _loop():
    while True:
        try:
            busy = tick()
        except Exception:                                     # a broken run.json must not end the queue
            busy = True
        time.sleep(1.0 if busy else 3.0)


def _ensure_thread():
    with _LOCK:
        if not _THREAD or not _THREAD[0].is_alive():
            t = threading.Thread(target=_loop, name="slab_runs", daemon=True)
            t.start()
            _THREAD[:] = [t]


def _hidden():
    try:
        with open(os.path.join(ROOT, HIDDEN), encoding="utf8") as fh:
            return set(json.load(fh))
    except (OSError, ValueError):
        return set()


def hide(rid):
    """A stored search off the list; its files stay where the page and the reports read them."""
    with _LOCK:
        h = _hidden() | {rid}
        os.makedirs(ROOT, exist_ok=True)
        with open(os.path.join(ROOT, HIDDEN), "w", encoding="utf8") as fh:
            json.dump(sorted(h), fh, indent=1)


def archive(rid):
    """A run off the list without erasing it: its folder moved to output/Slab_Comparison/runs_archive (a stored search is hidden instead)."""
    if rid.startswith(STORED):
        return hide(rid)
    stop(rid)
    with _LOCK:
        if os.path.isdir(folder(rid)):
            os.makedirs(ARCHIVE, exist_ok=True)
            shutil.move(folder(rid), os.path.join(ARCHIVE, rid))


def set_method(rid, method):
    """The search method of a run for its next run; a name made from the inputs follows the method, a name given by the user stays."""
    if rid.startswith(STORED) or method not in SCRIPTS:
        return _read(rid)
    with _LOCK:
        run = _read(rid)
        if run is None or run["method"] == method:
            return run
        auto = run.get("name") in (None, "", auto_name(run["values"], run["method"], run.get("label")))
        if run.get("ran") is None and run["state"] == "done":
            run["ran"] = run["method"]                        # the designs stay those of the method they were searched with
        run["method"] = method
        if auto:
            run["name"] = _unique(auto_name(run["values"], method, run.get("label")), rid)
        _write(run)
        return run


def where(rid):
    """The file or folder of a run on disk, for the Finder: the run folder, or the archive of a stored search."""
    return family(rid) if rid.startswith(STORED) else folder(rid)


def _stored():
    """The searches kept before the list, one per floor: family<floor>.csv with its _search.json, to be opened only."""
    out = []
    hidden = _hidden()
    for f in sorted(os.listdir(sc.OUTPUT_DIR)):
        if not (f.startswith("family") and f.endswith("_search.json")):
            continue
        suffix = f[len("family"):-len("_search.json")]
        if suffix and not suffix.startswith("_L_x") or not os.path.exists(os.path.join(sc.OUTPUT_DIR, f"family{suffix}.csv")):
            continue
        with open(os.path.join(sc.OUTPUT_DIR, f)) as fh:
            info = json.load(fh)
        floor = dict(L_x=slab_inputs.DEFAULTS["L_x"], L_y=slab_inputs.DEFAULTS["L_y"])
        for part in suffix.strip("_").split("_L_"):
            if part:
                k, v = ("L_" + part if not part.startswith("L_") else part)[:3], ("L_" + part if not part.startswith("L_") else part)[3:]
                floor[k] = float(v)
        b = (info.get("best") or [None])[0]
        if STORED + suffix in hidden:
            continue
        out.append(dict(id=STORED + suffix, method=info.get("method", "nsga"), values=floor, state="done", stored=True,
                        created=os.path.getmtime(os.path.join(sc.OUTPUT_DIR, f"family{suffix}.csv")), seconds=info.get("seconds"), n_mk=info.get("n_mk"),
                        best=dict(gwp=b["gwp"], text=f"{b['n_x']} x {b['n_y']}, L_z {b['L_z']:g}, h {b['h']:g}, e_x {b['e_x']:g}, n_E {b['n_E']}") if b else None))
    return out


def adopt(rid, src, values, method, label, created=None, seconds=None, best=None):
    """A search made outside the list (the size study) as a done run: its archive linked into the run folder, its inputs, a label."""
    import shutil
    d = folder(rid)
    os.makedirs(d, exist_ok=True)
    for a, b in ((src, "family.csv"), (src[:-4] + "_w.npy", "family_w.npy"), (src[:-4] + "_search.json", "family_search.json")):
        t = os.path.join(d, b)
        if os.path.exists(a) and not os.path.exists(t):
            try:
                os.link(a, t)
            except OSError:
                shutil.copy2(a, t)
    old = _read(rid) or {}
    run = dict(id=rid, method=method, state="done", created=created or os.path.getmtime(src), started=None, seconds=seconds, n=0, N=0, pid=None, error=None,
               best=best, n_mk=None, values=values, label=label)
    run["name"] = old.get("name") or auto_name(values, method, label)
    _write(run)
    return run


def save_active(rid):
    """The run open on the page, so that a new kernel opens it again."""
    os.makedirs(ROOT, exist_ok=True)
    with open(os.path.join(ROOT, "active.txt"), "w") as fh:
        fh.write(rid or "")


def load_active():
    """The archive of the run open when the page was last used, None for the stored search or when the run is gone."""
    try:
        with open(os.path.join(ROOT, "active.txt")) as fh:
            rid = fh.read().strip()
    except OSError:
        return None
    return family(rid) if rid and not rid.startswith(STORED) and os.path.exists(family(rid)) else None


def get(rid):
    if rid.startswith(STORED):
        return next((r for r in _stored() if r["id"] == rid), None)
    return _read(rid)


_RAN = {}


def _ran(r):
    """The method of the stored designs, read from the search info that the search writes itself, so it holds whichever process closed the run;
    a search info without a method is an NSGA-II run (it has the population)."""
    f = family(r["id"])[:-4] + "_search.json"
    try:
        t = os.path.getmtime(f)
        if _RAN.get(f, (None,))[0] != t:
            with open(f) as fh:
                info = json.load(fh)
            _RAN[f] = (t, info.get("method") or ("nsga" if "pop" in info else None))
        return _RAN[f][1] or r.get("ran")
    except (OSError, ValueError):
        return r.get("ran") or (r["method"] if r["state"] == "done" else None)


def listing():
    """Every run, newest first, as the page lists it."""
    _ensure_thread()
    with _LOCK:
        runs = [r for r in (_read(d) for d in (os.listdir(ROOT) if os.path.isdir(ROOT) else []) if os.path.isdir(folder(d))) if r]
    out = []
    for r in sorted(runs, key=lambda r: -r["created"]) + _stored():
        t = (time.time() - r["started"]) if r["state"] == "running" and r.get("started") else r.get("seconds")
        ran = None if r.get("stored") else _ran(r)
        pending = r["state"] not in ("queued", "running") and ran is not None and ran != r["method"]   # method changed, not run with it yet
        out.append(dict(id=r["id"], name=name(r), method=METHODS.get(r["method"], r["method"]), state=r["state"], stored=bool(r.get("stored")), n=r.get("n", 0), N=r.get("N", 0),
                        t=t, time=_hms(t) if t is not None else "", created=time.strftime("%d.%m. %H:%M", time.localtime(r["created"])),
                        changes=changes(r["values"]) if not r.get("stored") else [f"L_x = {r['values']['L_x']:g}", f"L_y = {r['values']['L_y']:g}", "stored before the list"],
                        best=r.get("best") or (_summary_best(r["id"]) if r.get("state") == "done" and not pending else None), n_mk=r.get("n_mk"), pending=pending, ran=METHODS.get(ran, ran) if ran else None, error=r.get("error"), openable=os.path.exists(family(r["id"])) and os.path.exists(family(r["id"])[:-4] + "_w.npy")))
    return out


def latest_for(i):
    """The newest done run of the floor of the inputs i, None when there is none."""
    for r in listing():
        if r["state"] != "done" or not r["openable"]:
            continue
        v = get(r["id"])["values"]
        if all(abs(float(v[k]) - float(i[k])) < 1e-9 for k in slab_inputs.FLOOR):
            return r["id"]
    return None
