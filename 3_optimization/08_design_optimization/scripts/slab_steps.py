"""slab_steps - the setup of notebooks/slab_comparison.ipynb: reads the stored search, runs it to the end first when it is missing or older than the model or the inputs, RECALCULATE forces it. The RC slab is computed live, in about a second."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slab_capacity as sc  # noqa: E402
import slab_report as rep  # noqa: E402

TOOL = os.path.join(HERE, "..", "..", "..", "2_simulation", "05_nonlinear_solver", "fesolver", "moment_curvature.py")


def hms(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


MODEL = (TOOL, os.path.join(HERE, "slab_capacity.py"), os.path.join(HERE, "slab_section.py"), os.path.join(HERE, "slab_guided.py"))


def why_compute(recalculate=False):
    """Why the search has to run, empty when the stored one is that of the inputs and the model."""
    path = sc.family_path()
    if recalculate:
        return "RECALCULATE = True"
    if not os.path.exists(path):
        return "no stored search for these inputs"
    newer = [os.path.basename(p) for p in MODEL if os.path.getmtime(p) > os.path.getmtime(path)]
    if newer:
        return ", ".join(newer) + " changed after the stored search"
    return rep.stale()


def compute(recalculate=False):
    """Reads the stored search; a missing or outdated one is run to the end first, the guided search of the page, as its own process."""
    t0 = time.time()
    path = sc.family_path()
    why = why_compute(recalculate)
    if why:
        print(f"running the guided search: {why}", flush=True)
        prog = path + ".progress"
        with open(path + ".log", "w") as log:
            p = subprocess.Popen([sys.executable, os.path.join(HERE, "slab_guided.py")], stdout=log, stderr=subprocess.STDOUT)
            last = ""
            while p.poll() is None:
                time.sleep(5)
                try:
                    n, N = map(int, open(prog).read().split())
                    now = f"  {n} / {N} steps, {hms(time.time() - t0)}"
                    if now.split(",")[0] != last.split(",")[0]:
                        print(now, flush=True)
                        last = now
                except (OSError, ValueError):
                    pass
        if p.returncode != 0:
            raise RuntimeError("the search failed:\n" + open(path + ".log").read()[-1500:])
    info = rep.search_info()
    if info:
        print(f"stored search: {info.get('method', '')}, {info['n_mk']} M-k curves, {hms(info['seconds'])}")
    print("read or computed in", hms(time.time() - t0))
