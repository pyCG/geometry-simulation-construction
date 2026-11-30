"""bench_mk_solver - the timings of the moment-curvature solver and of the searches for the paper (07_JP_MDO), on this computer.

    1. one design, serial: the reference solver (MK_SOLVER=reference, 25-point scan and brentq per curvature) against the compiled one
    2. 64 designs on 8 processes, a fresh pool each: reference, compiled (one design per process), and the population batched (mk_batch)
    3. the guided search of the floor, compiled, against the stored run of the reference solver (family_search.json), result compared

    python scripts/bench_mk_solver.py      -> output/Slab_Comparison/solver_benchmark.json   (about 5 min, run nothing else meanwhile)
"""
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "output", "Slab_Comparison", "solver_benchmark.json")
N_SERIAL, N_POOL, PROCS = 16, 64, 8


def _init(solver):
    from fesolver import moment_curvature as mc
    import slab_capacity as sc
    import slab_nsga as sn
    import mk_batch
    mc.SOLVER = solver
    sc.evaluate(sn.design(sn.start(1, 99)[0]))                 # imports and compiled kernels, on a design outside the set
    mk_batch.evaluate_population([sn.design(sn.start(1, 98)[0])])


def _one(row):
    import slab_capacity as sc
    return sc.evaluate(dict(row))


def _chunk(rows):
    import mk_batch
    return mk_batch.evaluate_population(rows)[0]


def sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main():
    import numba
    import numpy as np
    import slab_capacity as sc
    import slab_guided as sg
    import slab_nsga as sn
    from fesolver import moment_curvature as mc
    res = dict(machine=dict(cpu=sysctl("machdep.cpu.brand_string"), p_cores=int(sysctl("hw.perflevel0.physicalcpu") or 0), e_cores=int(sysctl("hw.perflevel1.physicalcpu") or 0),
                            l1d_p=int(sysctl("hw.perflevel0.l1dcachesize") or 0), l2_p=int(sysctl("hw.perflevel0.l2cachesize") or 0), memory=int(sysctl("hw.memsize") or 0),
                            python=platform.python_version(), numpy=np.__version__, numba=numba.__version__, arch=platform.machine()))
    # 1. serial
    rows = [sn.design(x) for x in sn.start(N_SERIAL, 5)]
    out = {}
    for solver in ("fast", "reference"):
        mc.SOLVER = solver
        sc.evaluate(dict(rows[0]))
        sc_cache = __import__("slab_section")._SOLIDS
        sc_cache.clear()                                     # every design builds its geometry, as in a search
        t = time.perf_counter(); r = [sc.evaluate(dict(q)) for q in rows]; out[solver] = (time.perf_counter() - t, r)
    tf, rf = out["fast"]; tr, rr = out["reference"]
    ok = [(a, b) for a, b in zip(rf, rr) if b.get("status") == "ok"]
    res["serial"] = dict(designs=len(rows), reference_s=tr / len(rows), fast_s=tf / len(rows), speedup=tr / tf,
                         max_rel_dM=max(abs(a["M_R"] - b["M_R"]) / abs(b["M_R"]) for a, b in ok),
                         same_decisions=all(str(a.get(k)) == str(b.get(k)) for a, b in zip(rf, rr) for k in ("n_mods", "s_mods", "e_h_mods", "gwp", "status")))
    mc.SOLVER = "fast"
    # 2. pools
    rows = [sn.design(x) for x in sn.start(N_POOL, 21)]
    pools = {}
    for name, solver, batched in (("reference", "reference", False), ("compiled", "fast", False), ("batched", "fast", True)):
        with Pool(PROCS, initializer=_init, initargs=(solver,)) as pool:
            pool.map(int, range(PROCS))
            t = time.perf_counter()
            pool.map(_chunk, [rows[i::PROCS] for i in range(PROCS)], chunksize=1) if batched else pool.map(_one, rows, chunksize=1)
            pools[name] = time.perf_counter() - t
    res["pool"] = dict(designs=len(rows), processes=PROCS, seconds=pools, speedup={k: pools["reference"] / v for k, v in pools.items()})
    # 3. guided search
    ref_info = json.load(open(sc.family_path()[:-4] + "_search.json"))
    path = os.path.join(sc.OUTPUT_DIR, "rerun_compiled", "family.csv")
    t = time.perf_counter(); info = sg.run(path=path, fresh=True); wall = time.perf_counter() - t
    same = [abs(a["gwp"] - b["gwp"]) < 1e-9 and all(a[k] == b[k] for k in ("n_x", "n_y", "L_z", "h", "e_x", "n_E", "A_f")) for a, b in zip(sorted(ref_info["best"], key=lambda d: (d["n_x"], d["n_y"])), sorted(info["best"], key=lambda d: (d["n_x"], d["n_y"])))]
    res["guided"] = dict(grids=info["pairs"], n_mk=info["n_mk"], n_mk_reference=ref_info["n_mk"], reference_s=ref_info["seconds"], compiled_s=info["seconds"], wall_s=wall,
                         speedup=ref_info["seconds"] / max(info["seconds"], 1), same_best_per_grid=all(same) and len(same) == len(ref_info["best"]), processes=max(1, os.cpu_count() - 2))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
