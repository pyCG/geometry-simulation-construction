"""Speed and memory of the linear solvers on the reduced systems of the WB1.0 module quarter, M1 CPU (user, 27 Nov 2026: "add it to
the report, how much memory, how the speed, like a senior nvidia").

The linear study of run_study.py timed every solver once at l_e 20 mm. This benchmark follows the timing rules of the GPU work
(15_GPU_FEM): a warm-up run that is discarded, then repeats with median and min-max, the phases timed apart, the true residual checked,
and the memory measured, on every element at every size so that the growth with the unknowns is seen.

  machine  measured ceilings of this M1 Pro: dense FP64 DGEMM (Accelerate, the BLAS under CHOLMOD) on 1 thread and on all cores, and
           the STREAM triad a = b + s c (Numba) on 1 and 8 threads. These are the roofline of the CPU, measured rather than taken
           from a data sheet.
  export   the reduced system K_r q = f_r of run_study.linear_case (the same quarter, the same deflection of 1 mm) for every element
           and l_e, with the rigid-body modes projected for AMG -> systems/<element>_le<l_e>.npz (cache, not in git).
  bench    every solver on every system in its own process, so that its memory is its own: peak resident memory above the loaded
           system (sampled every 2 ms), nnz(L), floating-point operations of the factorisation (sum of the squared column counts of L),
           the time of factorisation (analysis included, as fe_struct calls cho_factor afresh at every Newton iteration) and of the
           solve, the iterations of PCG and the true residual |f_r - K_r q| / |f_r|.
  threads  supernodal CHOLMOD with METIS on Hex20R l_e 10 with 1, 2, 4, 8 and 10 threads (OpenMP and Accelerate): strong scaling.
  refactor ordering and analysis once, then numeric factorisations only, against a fresh factorisation (child_refactor).

Every child runs under the memory guard of outputs/conv_mesh/guarded_queue.sh: it starts with >= 35 % free memory and >= 15 GB free disk,
and is stopped when free memory falls below 12 %, the disk below 10 GB or its own footprint passes 8 GB.

    ../../Parametrization/bin/python outputs/element_study/solver_bench.py [--parts machine export bench threads]   (from 10_Modeling)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SYS = HERE / "systems"
OUT = HERE / "solver_bench.json"
LOG = HERE / "solver_bench.log"
PY = sys.executable
ELEMENTS = ("TET10", "Hex20R", "Hex20", "Hex20W", "Hex27")
SIZES = (40.0, 30.0, 20.0, 15.0, 10.0)
SOLVERS = ("chol_sn_metis", "chol_sn_amd", "chol_simp_metis", "chol_simp_amd", "superlu", "pcg_amg", "pcg_jacobi")
#: SuperLU and Jacobi-PCG beyond this many unknowns take minutes each and add nothing to the ranking (they are the slowest at every
#: size up to it)
SLOW_LIMIT = 60_000
RTOL = 1e-8


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + s + "\n")


def load_out():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save_out(d):
    OUT.write_text(json.dumps(d, indent=1))


# ------------------------------------------------------------------ guard (as outputs/conv_mesh/guarded_queue.sh)
def free_pct():
    r = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    for line in r.splitlines():
        if "free percentage" in line:
            return int(line.split()[-1].rstrip("%"))
    return 100


def disk_gb():
    return shutil.disk_usage("/System/Volumes/Data").free / 2 ** 30


def guarded(cmd, env=None, timeout=1800):
    """Runs cmd as a child under the memory guard; returns its stdout (the JSON line) or an error dict."""
    import psutil
    while free_pct() < 35 or disk_gb() < 15:
        log("guard: waiting for memory/disk"); time.sleep(60)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    pp = psutil.Process(p.pid)
    t0 = time.time()
    while p.poll() is None:
        try:
            rss = pp.memory_info().rss / 2 ** 30
        except psutil.Error:
            rss = 0.0
        if rss > 8 or free_pct() < 12 or disk_gb() < 10 or time.time() - t0 > timeout:
            p.kill(); p.wait()
            return {"error": f"stopped by the guard: footprint {rss:.1f} GB, free {free_pct()} %, after {time.time() - t0:.0f} s"}
        time.sleep(0.5)
    out, err = p.communicate()
    lines = [l for l in out.splitlines() if l.startswith("{")]
    if p.returncode != 0 or not lines:
        return {"error": f"exit {p.returncode}: {err.strip().splitlines()[-1] if err.strip() else ''}"}
    return json.loads(lines[-1])


# ------------------------------------------------------------------ machine ceilings
def child_dgemm():
    n = 4096
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    A @ B                                                          # warm-up
    t = []
    for _ in range(5):
        t0 = time.perf_counter(); A @ B; t.append(time.perf_counter() - t0)
    return {"n": n, "seconds": sorted(t), "gflops": 2 * n ** 3 / np.median(t) / 1e9}


def child_triad(threads):
    import numba
    numba.set_num_threads(threads)

    @numba.njit(parallel=True, fastmath=False)
    def triad(a, b, c, s):
        for i in numba.prange(a.size):
            a[i] = b[i] + s * c[i]
    N = 40_000_000                                                 # 3 x 320 MB, far above the caches
    a, b, c = np.zeros(N), np.ones(N), np.full(N, 2.0)
    triad(a, b, c, 3.0)                                            # compile + first touch
    t = []
    for _ in range(10):
        t0 = time.perf_counter(); triad(a, b, c, 3.0); t.append(time.perf_counter() - t0)
    return {"N": N, "threads": threads, "seconds": sorted(t), "gbs": 24 * N / min(t) / 1e9}


def part_machine():
    d = load_out()
    m = {"cpu": "Apple M1 Pro (8 performance + 2 efficiency cores)", "memory_gb": 16, "python": platform.python_version(),
         "numpy": np.__version__}
    for thr in (1, 10):
        env = dict(os.environ, VECLIB_MAXIMUM_THREADS=str(thr), OMP_NUM_THREADS=str(thr))
        m[f"dgemm_{thr}"] = guarded([PY, __file__, "--child", "dgemm"], env=env)
        log("machine dgemm", thr, "threads:", round(m[f"dgemm_{thr}"].get("gflops", 0), 1), "GFLOP/s")
    for thr in (1, 8):
        m[f"triad_{thr}"] = guarded([PY, __file__, "--child", "triad", str(thr)])
        log("machine triad", thr, "threads:", round(m[f"triad_{thr}"].get("gbs", 0), 1), "GB/s")
    d["machine"] = m
    save_out(d)


# ------------------------------------------------------------------ export of the reduced systems
def part_export():
    SYS.mkdir(exist_ok=True)
    (SYS / ".gitignore").write_text("*\n")
    sys.path[:0] = [str(ROOT), str(HERE)]
    import run_study as rs
    for el in ELEMENTS:
        for l_e in SIZES:
            f = SYS / f"{el}_le{l_e:g}.npz"
            if f.exists():
                continue
            mesh, K, T, g, Kr, fr, t, E, nu = rs.system(rs.linear_case(el, l_e))
            X = mesh.nodes
            B6 = np.zeros((3 * len(X), 6))
            for k in range(3):
                B6[k::3, k] = 1.0
            B6[0::3, 3], B6[1::3, 3] = -X[:, 1], X[:, 0]
            B6[1::3, 4], B6[2::3, 4] = -X[:, 2], X[:, 1]
            B6[0::3, 5], B6[2::3, 5] = X[:, 2], -X[:, 0]
            Br = np.linalg.qr(T.T @ B6)[0]
            Kr = Kr.tocsc(); Kr.sort_indices()
            np.savez(f, data=Kr.data, indices=Kr.indices, indptr=Kr.indptr, shape=Kr.shape, f=np.asarray(fr, float), B=Br,
                     dofs=K.shape[0], nnz_K=K.nnz)
            log(f"export {f.name}: {Kr.shape[0]} unknowns, nnz {Kr.nnz}")


# ------------------------------------------------------------------ one solver on one system (child process)
class Peak:
    """Samples the resident memory of this process every 2 ms; peak above the baseline at start."""

    def __init__(self):
        import psutil
        self.p = psutil.Process(); self.base = self.p.memory_info().rss; self.peak = self.base; self.run = True
        self.t = threading.Thread(target=self._loop, daemon=True); self.t.start()

    def _loop(self):
        while self.run:
            self.peak = max(self.peak, self.p.memory_info().rss); time.sleep(0.002)

    def stop(self):
        self.run = False; self.t.join()
        return (self.peak - self.base) / 2 ** 20


def _stats(t):
    t = sorted(t)
    return {"median": float(np.median(t)), "min": t[0], "max": t[-1], "n": len(t)}


def child_bench(npz, solver):
    import gc
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    z = np.load(npz)
    A = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    f, B = z["f"], z["B"]
    n, nf = A.shape[0], float(np.linalg.norm(z["f"]))
    res = lambda x: float(np.linalg.norm(A @ x - f) / nf)          # noqa: E731
    gc.collect()
    out = {"n": n, "nnz": int(A.nnz)}
    pk = Peak()
    if solver.startswith("chol"):
        from sksparse.cholmod import cho_factor
        mode = "supernodal" if "_sn_" in solver else "simplicial"
        order = solver.rsplit("_", 1)[1]
        F = cho_factor(A, supernodal_mode=mode, order=order)       # warm-up
        x = F.solve(f)
        tf, ts = [], []
        reps = max(3, min(9, int(8.0 / max(1e-3, _time(lambda: cho_factor(A, supernodal_mode=mode, order=order))))))
        for _ in range(reps):
            del F; gc.collect()
            t0 = time.perf_counter(); F = cho_factor(A, supernodal_mode=mode, order=order); tf.append(time.perf_counter() - t0)
        for _ in range(max(reps, 5)):
            t0 = time.perf_counter(); x = F.solve(f); ts.append(time.perf_counter() - t0)
        out["mem_mb"] = pk.stop()
        cc = np.asarray(F.colcount, float)
        out.update(factor=_stats(tf), solve=_stats(ts), nnz_L=int(F.nnz), flops_factor=float((cc ** 2).sum()),
                   flops_solve=float(4 * cc.sum()), residual=res(x))
    elif solver == "superlu":
        lu = sla.splu(A, permc_spec="COLAMD"); x = lu.solve(f)
        tf, ts = [], []
        for _ in range(3):
            del lu; gc.collect()
            t0 = time.perf_counter(); lu = sla.splu(A, permc_spec="COLAMD"); tf.append(time.perf_counter() - t0)
        for _ in range(5):
            t0 = time.perf_counter(); x = lu.solve(f); ts.append(time.perf_counter() - t0)
        out["mem_mb"] = pk.stop()
        out.update(factor=_stats(tf), solve=_stats(ts), nnz_L=int(lu.L.nnz + lu.U.nnz), residual=res(x))
    elif solver == "pcg_amg":
        import pyamg
        Ar = A.tocsr()
        tb, ts, it = [], [], []
        for k in range(4):                                         # the first is the warm-up
            t0 = time.perf_counter()
            ml = pyamg.smoothed_aggregation_solver(Ar, B=B, strength="symmetric", max_coarse=500)
            t1 = time.perf_counter(); r = []
            x = ml.solve(f, tol=RTOL, accel="cg", maxiter=1000, residuals=r)
            t2 = time.perf_counter()
            if k:
                tb.append(t1 - t0); ts.append(t2 - t1); it.append(len(r) - 1)
        out["mem_mb"] = pk.stop()
        out.update(setup=_stats(tb), solve=_stats(ts), iterations=int(np.median(it)), levels=len(ml.levels),
                   operator_complexity=float(ml.operator_complexity()), residual=res(x))
    elif solver == "pcg_jacobi":
        M = sp.diags(1.0 / A.diagonal())
        ts = []
        for k in range(2):
            it = [0]
            t0 = time.perf_counter()
            x, info = sla.cg(A, f, rtol=RTOL, maxiter=40000, M=M, callback=lambda xk: it.__setitem__(0, it[0] + 1))
            if k:
                ts.append(time.perf_counter() - t0)
        out["mem_mb"] = pk.stop()
        out.update(solve=_stats(ts), iterations=it[0], residual=res(x))
    return out


def _time(fn):
    t0 = time.perf_counter(); fn(); return time.perf_counter() - t0


def child_refactor(npz, order):
    """Ordering and symbolic analysis once, then numeric factorisations only, against a fresh cho_factor every time (what fe_struct
    does at each Newton iteration). The second matrix has the same pattern and other values (1.01 K_r, its diagonal 0.1 % up), as a
    new tangent of the same mesh. sksparse 0.5: CholeskyFactor(A) is the analysis, factorize(A2) the numeric part."""
    import gc
    import scipy.sparse as sp
    from sksparse.cholmod import cho_factor, CholeskyFactor
    z = np.load(npz)
    A = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    A2 = (1.01 * A).tocsc(); A2.setdiag(A2.diagonal() * 1.001); A2.sort_indices()
    f = z["f"]
    reps = lambda t1: max(3, min(9, int(8.0 / max(1e-3, t1))))    # noqa: E731
    out = {"n": A.shape[0], "order": order}
    F = cho_factor(A2, supernodal_mode="supernodal", order=order)  # warm-up
    k = reps(_time(lambda: cho_factor(A2, supernodal_mode="supernodal", order=order)))
    t = []
    for _ in range(k):
        del F; gc.collect()
        t0 = time.perf_counter(); F = cho_factor(A2, supernodal_mode="supernodal", order=order); t.append(time.perf_counter() - t0)
    out["fresh"] = _stats(t)
    t = []
    for _ in range(3):
        t0 = time.perf_counter(); S = CholeskyFactor(A, order=order, supernodal_mode="supernodal"); t.append(time.perf_counter() - t0)
    out["analyse"] = _stats(t)
    S.factorize(A2, ldl=False)                                     # warm-up
    t = []
    for _ in range(k):
        t0 = time.perf_counter(); S.factorize(A2, ldl=False); t.append(time.perf_counter() - t0)
    out["numeric"] = _stats(t)
    x = S.solve(f)
    out["residual"] = float(np.linalg.norm(A2 @ x - f) / np.linalg.norm(f))
    out["is_super"], out["is_ll"] = bool(S.is_super), bool(S.is_ll)
    D = CholeskyFactor(A, order=order)                             # the defaults, as in the note of gpu_place.py (24 Nov 2026)
    t1 = _time(lambda: D.factorize(A2))
    out["numeric_defaults"] = {"seconds": t1, "is_super": bool(D.is_super), "is_ll": bool(D.is_ll)}
    return out


def child_natural(npz):
    """What fe_struct pays per Newton iteration: the matrix assembled in the METIS order of the first one, then a fresh supernodal
    cho_factor in the natural order (no ordering), against the fresh METIS factorisation and against a kept default analysis
    (CholeskyFactor(A, order="metis").factorize, repeated, warm), all on the second matrix A2 of child_refactor."""
    import gc
    import scipy.sparse as sp
    from sksparse.cholmod import cho_factor, CholeskyFactor
    z = np.load(npz)
    A = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    A2 = (1.01 * A).tocsc(); A2.setdiag(A2.diagonal() * 1.001); A2.sort_indices()
    f = z["f"]
    p = np.asarray(cho_factor(A, supernodal_mode="supernodal", order="metis").get_perm()).ravel().astype(np.int64)   # as fe_struct.analyse
    A2p = A2[p][:, p].tocsc(); A2p.sort_indices()
    reps = lambda t1: max(3, min(9, int(8.0 / max(1e-3, t1))))    # noqa: E731

    def timed(make):
        F = make()                                                 # warm-up
        k = reps(_time(make)); t = []
        for _ in range(k):
            del F; gc.collect()
            t0 = time.perf_counter(); F = make(); t.append(time.perf_counter() - t0)
        return _stats(t), F
    out = {"n": A.shape[0]}
    out["fresh_metis"], _ = timed(lambda: cho_factor(A2, supernodal_mode="supernodal", order="metis"))
    out["fresh_natural"], F = timed(lambda: cho_factor(A2p, supernodal_mode="supernodal", order="natural"))
    x = np.empty_like(f); x[p] = F.solve(f[p])
    out["residual_natural"] = float(np.linalg.norm(A2 @ x - f) / np.linalg.norm(f))
    D = CholeskyFactor(A, order="metis")
    D.factorize(A2)
    t = []
    for _ in range(out["fresh_metis"]["n"]):
        t0 = time.perf_counter(); D.factorize(A2); t.append(time.perf_counter() - t0)
    out["kept_default"] = _stats(t)
    out["kept_default_is_super"] = bool(D.is_super)
    out["residual_kept_default"] = float(np.linalg.norm(A2 @ D.solve(f) - f) / np.linalg.norm(f))
    return out


def part_natural():
    """child_natural on Hex20R at every size (27 Nov 2026, after the refactor part showed a kept supernodal analysis to be slower)."""
    d = load_out()
    R = d.setdefault("natural", {})
    for l_e in SIZES:
        key = f"Hex20R_le{l_e:g}"
        if key in R and "error" not in R[key]:
            continue
        r = guarded([PY, __file__, "--child", "natural", str(SYS / f"{key}.npz")])
        R[key] = r
        save_out(d)
        log(f"natural {key}: " + (r.get("error") or f"fresh METIS {r['fresh_metis']['median']:.3f} s, fresh natural "
                                  f"{r['fresh_natural']['median']:.3f} s, kept default {r['kept_default']['median']:.3f} s"))


def part_refactor():
    """Fresh factorisation against analysis once + numeric refactorisation, supernodal CHOLMOD, METIS and AMD."""
    d = load_out()
    R = d.setdefault("refactor", {})
    todo = [("Hex20R", l) for l in SIZES] + [(e, l) for e in ("TET10", "Hex27") for l in (20.0, 10.0)]
    for el, l_e in todo:
        for order in ("metis", "amd"):
            key = f"{el}_le{l_e:g}_{order}"
            if key in R and "error" not in R[key]:
                continue
            r = guarded([PY, __file__, "--child", "refactor", str(SYS / f"{el}_le{l_e:g}.npz"), order])
            r.update(element=el, l_e=l_e)
            R[key] = r
            save_out(d)
            log(f"refactor {key}: " + (r.get("error") or f"fresh {r['fresh']['median']:.3f} s, analyse {r['analyse']['median']:.3f} s, "
                                       f"numeric {r['numeric']['median']:.3f} s, defaults {r['numeric_defaults']['seconds']:.3f} s"))


def part_bench(elements=ELEMENTS, sizes=SIZES):
    d = load_out()
    B = d.setdefault("bench", {})
    for l_e in sizes:                                              # coarse to fine, so that the guard sees the growth
        for el in elements:
            npz = SYS / f"{el}_le{l_e:g}.npz"
            n = int(np.load(npz)["shape"][0])
            for s in SOLVERS:
                key = f"{el}_le{l_e:g}_{s}"
                if key in B and "error" not in B[key]:
                    continue
                if s in ("superlu", "pcg_jacobi") and n > SLOW_LIMIT:
                    B[key] = {"skipped": f"{n} unknowns > {SLOW_LIMIT}"}
                    continue
                t0 = time.time()
                r = guarded([PY, __file__, "--child", "bench", str(npz), s])
                r.update(element=el, l_e=l_e, solver=s, wall=time.time() - t0)
                B[key] = r
                save_out(d)
                msg = r.get("error") or (f"factor {r['factor']['median']:.3f} s, " if "factor" in r else "") + \
                    f"solve {r['solve']['median']:.3f} s, mem {r['mem_mb']:.0f} MB, res {r['residual']:.0e}"
                log(f"bench {key}: {msg}")


def part_threads():
    d = load_out()
    Th = d.setdefault("threads", {})
    npz = SYS / "Hex20R_le10.npz"
    for thr in (1, 2, 4, 8, 10):
        if str(thr) in Th and "error" not in Th[str(thr)]:
            continue
        env = dict(os.environ, OMP_NUM_THREADS=str(thr), VECLIB_MAXIMUM_THREADS=str(thr))
        Th[str(thr)] = guarded([PY, __file__, "--child", "bench", str(npz), "chol_sn_metis"], env=env)
        save_out(d)
        log(f"threads {thr}: factor {Th[str(thr)].get('factor', {}).get('median', float('nan')):.3f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["machine", "export", "bench", "threads"])
    ap.add_argument("--child", nargs="*")
    a = ap.parse_args()
    if a.child:
        kind = a.child[0]
        r = (child_dgemm() if kind == "dgemm" else child_triad(int(a.child[1])) if kind == "triad"
             else child_refactor(a.child[1], a.child[2]) if kind == "refactor"
             else child_natural(a.child[1]) if kind == "natural" else child_bench(a.child[1], a.child[2]))
        print(json.dumps(r))
        sys.exit(0)
    t0 = time.time()
    for p in a.parts:
        {"machine": part_machine, "export": part_export, "bench": part_bench, "threads": part_threads, "refactor": part_refactor,
         "natural": part_natural}[p]()
    log(f"done in {time.time() - t0:.0f} s")
