"""Element, mesh, solver and run-time study of the WB1.0 module quarter on the M1 CPU (user, 27 Nov 2026: "You need to check the 4
elements that we have TET10, Hex20W, Hex20R, Hex27, you need to do convergence tests, error tests, skewness ... the same for the
solver, analyse them"; "mesh convergence, solver analysis, runtime analysis, identification of zero-energy models, convergence,
everything that a fe software requires at industrial level"; "Use the Cem2 and M7").

One process runs every part one after the other, so the times are those of a run alone on this machine:

  linear   the module quarter of the test FOLD-S-24 (presets.wb10_module_quarter: the deck's support line and valley edge, symmetry
           on x = 0 and y = 0, an imposed deflection of 1 mm on the web top and the ridge line), linear elastic E_c, nu, every element
           (TET10, Hex20R 2x2x2, Hex20 3x3x3, Hex20W, Hex27) at l_e 40, 30, 20, 15, 10 mm: unknowns, nnz, the stiffness k = F / w and the
           energy U = F w / 2, the element quality (scaled Jacobian), the times of the mesh, the assembly, the constraints, the
           factorisation and the solve, and at l_e 40 the smallest eigenvalues of the reduced stiffness (zero-energy modes).
  solvers  at l_e 20 for every element: the reduced system by CHOLMOD (supernodal and simplicial, METIS and AMD orderings), SuperLU,
           PCG with smoothed-aggregation AMG (rigid-body modes) and PCG with Jacobi: time and true relative residual.
  nonlinear the hinged-plate, push-beam quarter of the PU study (outputs/pu_study/make_cases.module_quarter, the R6 solver), Cem2 at
           l_e 40, 30, 20 and M7 at 30, 20 (M7 reaches f_t, G_F only at bands up to about 26.5 mm), TET10, Hex20R, Hex20W, Hex27, each
           through the recorder of the workflow (every field, rovings, cracks) into simulations/ as elstudy_wb10_mq_<el>_<law>_le<l_e>.

Writes outputs/element_study/linear.json, solvers.json, nonlinear.json (filled as it goes) and run_study.log.

    ../../Parametrization/bin/python outputs/element_study/run_study.py [--parts linear solvers nonlinear]     (from 10_Modeling)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                            # 10_Modeling
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "outputs" / "pu_study"))

from fesolver import presets as P                                 # noqa: E402
from fesolver import run as R                                     # noqa: E402
from fesolver.geometry import apply_lines, build_module, touching_facets   # noqa: E402
from fesolver.real_assembly import case_solids                    # noqa: E402

ELEMENTS = {"TET10": {"element": "TET10"}, "Hex20R": {"element": "HEX20"}, "Hex20": {"element": "HEX20", "n_gauss": 3},
            "Hex20W": {"element": "HEX20", "tips": "wedge"}, "Hex27": {"element": "HEX27", "n_gauss": 3}}
SIZES = (40.0, 30.0, 20.0, 15.0, 10.0)
NL_ELEMENTS = ("TET10", "Hex20R", "Hex20W", "Hex27")
NL_SIZES = {"c2": (40.0, 30.0, 20.0), "m7": (30.0, 20.0)}
#: l_e 20 for the recommended element only (27 Nov 2026: 20 runs are more than 10 h on the M1; every element at 40 and 30 with Cem2 and
#: at 30 with M7, Hex20R also at 20 with both laws, the mesh objectivity of the element the study recommends)
NL_FINE_ONLY = {20.0: ("Hex20R",)}
SIM = ROOT / "simulations"
LOG = HERE / "run_study.log"


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


def hms(s):
    s = int(round(float(s)))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def linear_case(el, l_e):
    c = P.wb10_module_quarter("c2")
    c.update(ELEMENTS[el], mesh_size=float(l_e), name=f"lin_{el}_le{l_e:g}")
    c["loads"] = [dict(c["loads"][0], u=[0, 0, -1.0], scale="none")]
    return c


def system(case):
    """Mesh, stiffness and the reduced system of the case with its times."""
    t = {}
    t0 = time.perf_counter()
    mod = build_module(case["parameters"])
    solids = apply_lines(case_solids(case, mod, case["kind"], [])[0], case)     # the support and load lines as cuts of the facets
    by_index = {s["index"]: s for s in solids}
    pairs = touching_facets(solids)
    t["geometry"] = time.perf_counter() - t0; t0 = time.perf_counter()
    mesh = R.mesh_case(case, solids, float(case["mesh_size"]))
    t["mesh"] = time.perf_counter() - t0; t0 = time.perf_counter()
    E, nu = float(case["analysis"]["E"]), float(case["analysis"]["nu"])
    K = R.mesh_stiffness(mesh, E, nu).tocsr()
    t["assembly"] = time.perf_counter() - t0; t0 = time.perf_counter()
    pres = dict(case["loads"][0], scale="none")
    sysm = R.assemble_and_factor(mesh, by_index, pairs, case["supports"], dict(E=E, nu=nu), lambda *a, **k: None, None, "nts", None, "auto",
                                 E=E, K=K, prescribed=pres, factor=False)
    t["constraints"] = time.perf_counter() - t0
    T, g = sysm["T"].tocsc(), np.asarray(sysm["g"], float)
    Kr = (T.T @ K @ T).tocsc()
    fr = -(T.T @ (K @ g))
    return mesh, K, T, g, Kr, fr, t, E, nu


def quality(mesh):
    q = dict(getattr(mesh, "quality", {}) or {})
    out = {k: q.get(k) for k in ("sj_min", "sj_mean", "sj_gauss_min", "n_collapsed", "tet_vol_min")}
    if not R.is_hex(mesh):
        try:
            from fesolver.mesh_quality import tet_scaled_jacobian
            sj = np.asarray(tet_scaled_jacobian(mesh.nodes, mesh.tets), float)
            out.update(tet_sj_min=float(sj.min()), tet_sj_mean=float(sj.mean()), tet_sj_below_0p2=float((sj < 0.2).mean()))
        except Exception as e:                                       # noqa: BLE001
            out["tet_sj_error"] = str(e)
    return out


def part_linear():
    out = json.loads((HERE / "linear.json").read_text()) if (HERE / "linear.json").exists() else {}
    for el in ELEMENTS:
        for l_e in SIZES:
            key = f"{el}_le{l_e:g}"
            if key in out and "k" in out[key]:
                continue
            try:
                case = linear_case(el, l_e)
                mesh, K, T, g, Kr, fr, t, E, nu = system(case)
                from sksparse.cholmod import cho_factor
                t0 = time.perf_counter(); F = cho_factor(Kr, order="metis", supernodal_mode="supernodal"); t["factor"] = time.perf_counter() - t0
                t0 = time.perf_counter(); q = F.solve(fr); t["solve"] = time.perf_counter() - t0
                u = T @ q + g
                res = float(np.linalg.norm(Kr @ q - fr) / np.linalg.norm(fr))
                f = K @ u
                imp = np.nonzero(np.abs(g) > 0)[0]
                Fz = -float(f[imp].sum())                             # the force on the imposed dofs (u_z only), the quarter
                U = 0.5 * float(u @ f)
                r = dict(element=el, l_e=l_e, dofs=int(K.shape[0]), retained=int(Kr.shape[0]), nnz_K=int(K.nnz), nnz_Kr=int(Kr.nnz),
                         nnz_L=int(F.nnz), elements=int(len(R.elements_of(mesh))), k=4 * Fz / 1.0, U=4 * U, residual=res,
                         times=t, quality=quality(mesh))
                if l_e == SIZES[0]:                                  # zero-energy modes: the smallest eigenvalues of K_r
                    from scipy.sparse.linalg import LinearOperator, eigsh
                    n = Kr.shape[0]
                    op = LinearOperator((n, n), matvec=lambda x: F.solve(x), dtype=float)
                    mu = eigsh(op, k=8, which="LM", return_eigenvectors=False)            # 1 / lambda, the largest
                    lam_min = np.sort(1.0 / mu)
                    lam_max = float(eigsh(Kr, k=1, which="LA", return_eigenvectors=False)[0])
                    r["eig"] = dict(smallest=lam_min.tolist(), largest=lam_max, ratio=(lam_min / lam_max).tolist())
                out[key] = r
                log(f"linear {key}: dofs {r['dofs']}, k {r['k'] / 1e3:.4f} kN/mm, U {r['U']:.2f} N mm, res {res:.1e}, mesh {t['mesh']:.2f} s, "
                    f"assembly {t['assembly']:.2f} s, constraints {t['constraints']:.2f} s, factor {t['factor']:.2f} s, solve {t['solve']:.3f} s"
                    + (f", lambda_min/max {r['eig']['ratio'][0]:.2e}" if "eig" in r else ""))
            except Exception as e:                                   # noqa: BLE001
                out[key] = dict(element=el, l_e=l_e, error=f"{type(e).__name__}: {e}")
                log(f"linear {key}: FAILED {type(e).__name__}: {e}"); traceback.print_exc()
            save("linear.json", out)


def part_solvers():
    out = json.loads((HERE / "solvers.json").read_text()) if (HERE / "solvers.json").exists() else {}
    from sksparse.cholmod import cho_factor
    import scipy.sparse.linalg as sla
    import pyamg
    for el in ELEMENTS:
        if el in out:
            continue
        case = linear_case(el, 20.0)
        mesh, K, T, g, Kr, fr, t, E, nu = system(case)
        nf = np.linalg.norm(fr)
        rows = {}

        def rec(name, fn):
            try:
                t0 = time.perf_counter(); x, extra = fn(); dt = time.perf_counter() - t0
                rows[name] = dict(seconds=dt, residual=float(np.linalg.norm(Kr @ x - fr) / nf), **extra)
            except Exception as e:                                   # noqa: BLE001
                rows[name] = dict(error=f"{type(e).__name__}: {e}")
        for mode in ("supernodal", "simplicial"):
            for order in ("metis", "amd"):
                rec(f"CHOLMOD {mode} {order}", lambda mode=mode, order=order: (cho_factor(Kr, order=order, supernodal_mode=mode).solve(fr), {}))
        rec("SuperLU (scipy)", lambda: (sla.splu(Kr, permc_spec="COLAMD").solve(fr), {}))
        X = mesh.nodes                                               # rigid-body modes of the free nodes for the AMG near-nullspace
        B6 = np.zeros((3 * len(X), 6))
        for k in range(3):
            B6[k::3, k] = 1.0
        B6[0::3, 3], B6[1::3, 3] = -X[:, 1], X[:, 0]
        B6[1::3, 4], B6[2::3, 4] = -X[:, 2], X[:, 1]
        B6[0::3, 5], B6[2::3, 5] = X[:, 2], -X[:, 0]
        Br = np.linalg.qr(T.T @ B6)[0]

        def amg():
            ml = pyamg.smoothed_aggregation_solver(Kr.tocsr(), B=Br, strength="symmetric", max_coarse=500)
            it = []
            x = ml.solve(fr, tol=1e-8, accel="cg", maxiter=500, residuals=it)
            return x, dict(iterations=len(it) - 1, levels=len(ml.levels))
        rec("PCG + SA-AMG (rigid-body modes)", amg)

        def jac():
            d = Kr.diagonal(); it = [0]
            x, info = sla.cg(Kr, fr, rtol=1e-8, maxiter=20000, M=sp.diags(1.0 / d), callback=lambda xk: it.__setitem__(0, it[0] + 1))
            return x, dict(iterations=it[0], converged=info == 0)
        rec("PCG + Jacobi", jac)
        out[el] = dict(retained=int(Kr.shape[0]), nnz_Kr=int(Kr.nnz), solvers=rows)
        log(f"solvers {el} l_e 20, {Kr.shape[0]} unknowns: " + "; ".join(f"{k} {v.get('seconds', float('nan')):.2f} s res {v.get('residual', float('nan')):.1e}"
                                                                   + (f" ({v['iterations']} it)" if "iterations" in v else "") for k, v in rows.items()))
        save("solvers.json", out)


def record(case_file, sim):
    """One run through the workflow's recorder in its own process (27 Nov 2026: in one process the runs one after the other grew to
    8.7 GB and the memory guard stopped them), from 14_Production as the queues run it."""
    import subprocess
    prod = Path(__file__).resolve().parents[3] / "14_Production"
    py = Path(__file__).resolve().parents[4] / "Parametrization" / "bin" / "python"
    p = subprocess.run([str(py), "-m", "wbpipe.record_nl", str(case_file), "--out", str(sim)], cwd=prod, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"record_nl exit {p.returncode}: {p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ''}")
    return 0


def part_nonlinear():
    import make_cases as mc
    out = json.loads((HERE / "nonlinear.json").read_text()) if (HERE / "nonlinear.json").exists() else {}
    (HERE / "cases").mkdir(exist_ok=True)
    for law, sizes in NL_SIZES.items():
        for l_e in sizes:
            for el in NL_ELEMENTS:
                if l_e in NL_FINE_ONLY and el not in NL_FINE_ONLY[l_e]:
                    continue
                name = f"elstudy_wb10_mq_{el}_{P.LAW_TAG[law]}_le{l_e:g}"
                if name in out and out[name].get("done"):
                    continue
                c = mc.module_quarter(law)
                c.update(ELEMENTS[el], name=name, mesh_size=float(l_e))
                f = HERE / "cases" / f"{name}.json"
                f.write_text(json.dumps(c, indent=1, default=lambda o: np.asarray(o).tolist()))
                t0 = time.time()
                try:
                    rc = record(f, SIM)
                    m = json.loads((SIM / f"{name}_nl_meta.json").read_text())
                    cv = m["curve"]; tol = float(m["analysis"].get("tol", 0.05))
                    ok = [i for i, r in enumerate(cv["resid"]) if r <= tol + 1e-12]
                    F = [4 * cv["F"][i] / 1e3 for i in ok]
                    out[name] = dict(done=True, rc=rc, element=el, law=law, l_e=l_e, dofs=m.get("dofs"), seconds=m.get("seconds"),
                                     setup=m.get("setup_seconds"), setup_parts=m.get("setup_parts"), steps=len(cv["F"]), converged=len(ok),
                                     F_max=max(F) if F else None, w_at_F_max=cv["w"][ok[int(np.argmax(F))]] if F else None,
                                     stop=m.get("stop_reason", ""), machine=m.get("machine"))
                    log(f"nonlinear {name}: {hms(time.time() - t0)}, F_max {out[name]['F_max']} kN (x 4), {len(ok)}/{len(cv['F'])} steps in equilibrium")
                except Exception as e:                               # noqa: BLE001
                    out[name] = dict(done=True, error=f"{type(e).__name__}: {e}", element=el, law=law, l_e=l_e, seconds=time.time() - t0)
                    log(f"nonlinear {name}: FAILED {type(e).__name__}: {e}"); traceback.print_exc()
                save("nonlinear.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["linear", "solvers", "nonlinear"])
    a = ap.parse_args()
    log(f"=== run_study {time.strftime('%Y-%m-%d %H:%M:%S')} parts {a.parts}")
    for p_ in a.parts:
        t0 = time.time()
        {"linear": part_linear, "solvers": part_solvers, "nonlinear": part_nonlinear}[p_]()
        log(f"=== part {p_} done in {hms(time.time() - t0)}")
