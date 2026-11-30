"""Stage 2, Solver: every valid design through the in-house FE solver (fesolver), one result file per design.

With fields on, the raw surface fields of every step stay in fields/<design>/ (skin.npz, steps.npz); the web stage
builds the page from them, so a change of the visualisation never needs a new FE run.
A result is keyed by the design id, the solver settings and the hash of the solver's source code, so a design already
solved with the same code and settings is read from disk, and a change of the solver reruns every design. Each design
runs in its own process; a design that fails is recorded with its error and the campaign goes on.

law "linear":  fesolver.run, the imposed deflection scaled to first cracking: F_cr, the load at which the largest principal
               stress reaches f_ct (seconds per design).
law "c2"/"m7": fesolver.nlrun with Cementitious2 or the microplane model M7 and the embedded rovings, 'light' (only the
               load-deflection curve is kept): F_max over the steps in equilibrium (residual <= 10 %, nlrun.NO_EQUILIBRIUM),
               w at F_max, the last step in equilibrium (minutes per design).
Capacity M_R = F L / 4 with the span L between the support lines (12_MDO moment_from_fmax).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .config import Solver
from .design import Design
from .paths import add_thesis_packages, modeling
from .timing import hms

add_thesis_packages()

NO_EQUILIBRIUM = 0.10


def solver_code_hash() -> str:
    """Hash of every source file of fesolver (and the calibration module nlrun reads): the version of the physics."""
    h = hashlib.sha256()
    m = modeling()                                              # 10_Modeling, or the tree of WBPIPE_MODELING
    files = sorted((m / "fesolver").rglob("*.py")) + [m / "outputs" / "module_calibration.py"]
    for f in files:
        if f.exists():
            h.update(f.relative_to(m).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def result_key(d: Design, solver: Solver, code: str) -> str:
    from .config import without_late_defaults                   # fields added later count only when set (the keys of before stay)
    s = without_late_defaults("solver", dict(solver.model_dump())); s.pop("processes")   # the parallelism does not change a result
    s.pop("w_max")                                              # the extension is checked on the result (failed or w reached)
    return hashlib.sha256(json.dumps(dict(uid=d.uid, solver=s, code=code), sort_keys=True).encode()).hexdigest()[:16]


def case_rule_hash() -> str:
    """The version of the FE case rule (wbpipe/geometry.py: supports, load band, material of every design): the hash of its syntax
    tree without docstrings, so a comment or a docstring does not rerun a campaign, a change of the rule does."""
    import ast
    from .paths import HERE
    tree = ast.parse((HERE / "geometry.py").read_text())
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()[:16]


def design_stamps(d: Design, solver: Solver, code: str, material: str = "wb20", rule: str | None = None) -> dict:
    """The identity of one FE result (plan J2), written into every result file: geometry (the design and the case rule), mesh,
    solver (settings and fesolver source) and material. The file name keeps the key of result_key (design, solver settings,
    fesolver), so the results on disk stay valid; the geometry and material stamps are checked on top of it (stamps_match)."""
    from .config import LATE_DEFAULTS, STAMP_LATE
    s = dict(solver.model_dump()); s.pop("processes"); s.pop("w_max")
    for k in STAMP_LATE:                                         # fields after the stamps: in the stamp only when set (the stamps of before stay)
        if s.get(k) == LATE_DEFAULTS["solver"][k]:
            s.pop(k, None)
    return dict(geometry=dict(uid=d.uid, parameters=d.parameters(), case_rule=rule or case_rule_hash()),
                mesh=dict(mesh_size=float(solver.mesh_size), element="TET10"),
                solver=dict(settings=s, fesolver=code), material=dict(preset=material))


def stamps_match(recorded: dict | None, current: dict) -> bool:
    """A result written before the stamps (no record) is accepted on its key alone; a recorded stamp must equal the current one."""
    if not recorded:
        return True
    return json.dumps(recorded, sort_keys=True) == json.dumps(current, sort_keys=True)


def record(raw: dict, key: str, code: str, stamps: dict) -> dict:
    """The result file of one design, the same for every executor: what run_design returned, its key, fesolver hash and stamps."""
    return dict(raw, key=key, fesolver=code, stamps=stamps)


def plan(designs: list[Design], solver: Solver, stage_dir: Path, material: str = "wb20"):
    """The per-design cache of the solver stage, shared by the local and the Slurm executor. Returns (code, todo, results):
    todo = [(design, result file, stamps)] to solve, results = {uid: result} read from disk."""
    code, rule = solver_code_hash(), case_rule_hash()
    res_dir = stage_dir / "results"; res_dir.mkdir(parents=True, exist_ok=True)
    todo, results = [], {}
    for d in designs:
        k = result_key(d, solver, code)
        f = res_dir / f"{d.uid}_{k}.json"
        st = design_stamps(d, solver, code, material, rule)
        r = json.loads(f.read_text()) if f.exists() else None
        need = ["steps.npz"] + (["cracks.npz"] if solver.law != "linear" else [])
        if r is not None and not stamps_match(r.get("stamps"), st):
            r = None                                                     # case rule or material changed since: solved again
        if r is not None and solver.fields and solver.law != "linear" and r.get("ok") and r.get("crack_dirs") != 3:
            r = None                                                     # recorded before the three crack directions: solved again
        short = r is not None and solver.w_max and r.get("ok") and r.get("curve") and not r.get("failed", False) and \
            float(r.get("w_end", solver.w_imposed)) < solver.w_max - 1e-9 and r.get("step_Fmax", 0) >= len(r["curve"]["w"])
        if r is not None and not short and (not solver.fields or not r.get("ok") or all(Path(r.get("fields", "/nonexistent"), f).exists() for f in need)):
            results[d.uid] = r                                         # on disk, with its fields when fields are asked for
        else:
            todo.append((d, f, st))
    return code, todo, results


def _scalars(case):
    return {s["name"]: s["value"] for s in case.scalars}


class _StepRecorder:
    """What the step hook of fesolver.nonlinear.solve sees at every step (the full displacement vector and the
    Reinforcement), kept for the views, so fesolver is not changed:

    rovings: the end points of each piece (the shape functions of its host element, as the solver ties it), their
             displacements, the axial strain, the roving stress of the law (tension only, f_ru, the residual after
             rupture) and the rupture flag;
    cracks:  the smeared cracks as the coupon page and ATENA draw them: a plate at every integration point that ever opens
             past W_MIN, w = (eps_1 - f_t/E) h with h the band of the element, sized by the element (cube root of its volume
             over the points), normal to the largest principal strain at its first opening (a fixed crack), and per step
             its opening and the displacement of the point (fesolver/coupon_html._cracks)."""

    W_MIN = 0.02            # mm, the smallest opening drawn (coupon_html)

    def __init__(self, f_t: float, E: float):
        self.f_t, self.E = float(f_t), float(E)
        self.X = self.tets = None; self.rov = []; self.geom = None; self.cr = None

    def _ends(self, rf, V):
        if getattr(rf, "pieces", "step") == "host":                        # Hex20R: both ends in one element, S = N(xi_1) - N(xi_0) (21 Nov 2026)
            import numpy as np
            n0 = np.asarray(rf.D) // 3
            # bond="slip" (29 Nov 2026): the slip dofs of the roving nodes sit after the mesh nodes; the drawn ends follow the host
            # element (the transverse tie), so only the columns of mesh nodes are taken (the slip itself is in curve.slip_max)
            on = n0 < len(V)
            n0 = np.where(on, n0, 0)
            w0, S = np.where(on, rf.piece_w0, 0.0), np.where(on, rf.S, 0.0)
            a = (w0[:, :, None] * V[n0]).sum(1)
            return a, a + (S[:, :, None] * V[n0]).sum(1)
        nn = rf.S.shape[1] // 2
        n0, n1 = rf.D[:, :nn] // 3, rf.D[:, nn:] // 3
        return (-rf.S[:, :nn, None] * V[n0]).sum(1), (rf.S[:, nn:, None] * V[n1]).sum(1)

    def _crack_setup(self):
        import numpy as np
        from fesolver import elements as el
        from fesolver import nonlinear as nl
        from fesolver import recovery as rc
        X, tets = np.asarray(self.X, float), np.asarray(self.tets)
        elm, ngp = getattr(self, "element", None), int(getattr(self, "ngp", 4) or 4)
        et = nl.element_type(tets, elm)
        if et == "TET10":
            B, _, _ = nl._gp_B(X, tets, 4)
            gp = rc.gp_xyz(X, tets, 4); T, g = gp.shape[:2]
            size = np.repeat(np.cbrt(np.abs(el.jacobians(X, tets)[2]) / g), g)
            Ng = rc.gp_N(tets, 4)
        else:                                                              # Hex20R, Hex27 (21 Nov 2026): their own rule (2x2x2, 3x3x3), the plate sized by its point's volume
            B, _, W = nl._gp_B(X, tets, ngp, elm)
            T, g = len(tets), len(B)
            Ng = rc.gp_N(tets, ngp, et)                                    # (g, 20 or 27), the same in every element
            gp = np.einsum("gc,tci->tgi", Ng, X[tets])
            size = np.cbrt(np.abs(np.stack(W, axis=1))).reshape(-1)
        self.cr = dict(B=B, Ng=Ng, x0=gp.reshape(-1, 3), size=size, h=np.repeat(nl.element_bands(X, tets, elm), g),
                       normal=np.zeros((3, T * g, 3)), seen=np.zeros((3, T * g), bool), steps=[])      # per crack direction 1, 2, 3

    def _cracks(self, u):
        import numpy as np
        from fesolver import recovery as rc
        if self.cr is None:
            self._crack_setup()
        C, tets = self.cr, np.asarray(self.tets)
        n3 = 3 * len(self.X)
        if getattr(self, "gnl", False):                                  # a large-displacement run: the Green-Lagrange strain (a rotation is no crack)
            from fesolver import nonlinear as nl
            from fesolver import elements as el
            ue = u[:n3][el.element_dofs(tets)]
            e = np.stack([nl.green_lagrange(Bg, ue)[0] for Bg in C["B"]], axis=1).reshape(-1, 6)
        else:
            e = rc.gp_strains(C["B"], tets, u[:n3]).reshape(-1, 6)
        if getattr(self, "keep_strains", False):                         # the law "elastic": the strains of every step (wbpipe.elastic.first_cracking)
            self.strains = getattr(self, "strains", [])
            self.strains.append(e.copy())
        if not getattr(self, "crack_plates", True):                      # the law "elastic": no crack plates (no fields are kept)
            return
        M = np.empty((len(e), 3, 3))
        M[:, 0, 0], M[:, 1, 1], M[:, 2, 2] = e[:, 0], e[:, 1], e[:, 2]
        M[:, 0, 1] = M[:, 1, 0] = 0.5 * e[:, 3]; M[:, 1, 2] = M[:, 2, 1] = 0.5 * e[:, 4]; M[:, 0, 2] = M[:, 2, 0] = 0.5 * e[:, 5]
        lam, Q = np.linalg.eigh(M)                                       # ascending: column 2 the largest principal strain
        du = np.einsum("gc,tci->tgi" if C["Ng"].ndim == 2 else "tgc,tci->tgi", C["Ng"], u[:n3].reshape(-1, 3)[tets]).reshape(-1, 3)
        step = []
        for k, col in enumerate((2, 1, 0)):                              # crack direction 1, 2, 3 (as ATENA): the principal strains past f_t/E
            w = (lam[:, col] - self.f_t / self.E) * C["h"]
            on = np.flatnonzero(w >= self.W_MIN)
            new = on[~C["seen"][k][on]]; C["normal"][k][new] = Q[new, :, col]; C["seen"][k][new] = True   # fixed at its first opening
            step.append((on, w[on].astype(np.float32), du[on].astype(np.float32)))
        C["steps"].append(step)

    def add(self, u, rf):
        import time as _t
        t0 = _t.perf_counter()
        try:
            self._add(u, rf)
        finally:
            self.seconds = getattr(self, "seconds", 0.0) + _t.perf_counter() - t0     # the recorder's own time (the run time without it: a mesh study)

    def _add(self, u, rf):
        import numpy as np
        u = np.asarray(u, float)
        if self.geom is None:
            p0, p1 = self._ends(rf, np.asarray(self.X, float))
            self.geom = dict(p0=p0, p1=p1, area=np.asarray(rf.A, float))
        U = u[: rf.n].reshape(-1, 3)
        e = rf.strain(u)
        em = rf.eps_max(e)
        u0, u1 = self._ends(rf, U)
        self.rov.append(dict(u0=u0.astype(np.float32), u1=u1.astype(np.float32), eps=(1e3 * e).astype(np.float32),
                             sigma=rf.sigma(e).astype(np.float32), broken=(rf.gone(em) | rf.broken).astype(np.int8)))
        self._cracks(u)
        if getattr(self, "springs", None):                                # the interface: overlap (+ closed) and pressure of every row
            ov = np.concatenate([q.overlap(u) for q in self.springs])
            pr = np.concatenate([q.force(u) / np.maximum(q.area, 1e-9) for q in self.springs])
            P = np.concatenate([q.nodes[:, 0] for q in self.springs])
            self.ct = getattr(self, "ct", []); self.ct.append(dict(ov=ov.astype(np.float32), p=pr.astype(np.float32), du=U[P].astype(np.float32)))

    def save_contact(self, path: Path):
        """The interface of every step: the node of the row, its normal, area and kind, its overlap (> 0 closed, < 0 the gap) and
        its pressure sigma_n = kappa max(overlap, 0) / area [MPa]."""
        import numpy as np
        if not getattr(self, "ct", None):
            return False
        X = np.asarray(self.X, float)
        P = np.concatenate([q.nodes[:, 0] for q in self.springs])
        n = -np.concatenate([q.v[:, 0, :] for q in self.springs]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        kind = np.concatenate([np.asarray([0 if str(k) == "contact" else 1 for k in q.kind]) for q in self.springs]).astype(np.int8)
        np.savez(path, x=X[P].astype(np.float32), n=n.astype(np.float32), area=np.concatenate([q.area for q in self.springs]).astype(np.float32),
                 kind=kind, ov=np.stack([c["ov"] for c in self.ct]), p=np.stack([c["p"] for c in self.ct]), du=np.stack([c["du"] for c in self.ct]))
        return True

    def save(self, fd: Path, A_warp: float):
        import numpy as np
        if not self.rov:
            return False
        st = {k: np.stack([q[k] for q in self.rov]) for k in self.rov[0]}
        np.savez(fd / "rovings.npz", p0=self.geom["p0"], p1=self.geom["p1"], warp=(np.isclose(self.geom["area"], A_warp)).astype(np.int8), **st)
        C = self.cr
        S = len(C["steps"]); parts = []
        for k in range(3):                                               # the plates of the three directions, one after the other
            ever = np.flatnonzero(C["seen"][k]); pos = -np.ones(C["seen"].shape[1], int); pos[ever] = np.arange(len(ever))
            W = np.zeros((S, len(ever)), np.float32); DU = np.zeros((S, len(ever), 3), np.float32)
            for i, step in enumerate(C["steps"]):
                on, w, du = step[k]; W[i, pos[on]] = w; DU[i, pos[on]] = du
            parts.append((ever, W, DU, np.full(len(ever), k + 1, np.int8)))
        ev = np.concatenate([q[0] for q in parts])
        np.savez(fd / "cracks.npz", x0=C["x0"][ev].astype(np.float32), size=C["size"][ev].astype(np.float32),
                 normal=np.concatenate([C["normal"][k][q[0]] for k, q in enumerate(parts)]).astype(np.float32),
                 w=np.concatenate([q[1] for q in parts], axis=1), du=np.concatenate([q[2] for q in parts], axis=1),
                 direction=np.concatenate([q[3] for q in parts]), w_min=self.W_MIN)
        return True


def _recording(rec: _StepRecorder, stop_drop: float = 0.0):
    """fesolver.nonlinear.solve with the step hook wrapped: the recorder sees each step before nlrun's own hook."""
    import contextlib
    import fesolver.nonlinear as nlm

    @contextlib.contextmanager
    def cm():
        orig = nlm.solve

        def solve(*a, **k):
            on, rf = k.get("on_step"), k.get("reinf")
            if on is not None and rf is not None:
                rec.X = a[0] if a else k["nodes"]
                rec.tets = a[1] if len(a) > 1 else k["tets"]
                rec.springs = list((k.get("extra") or {}).get("springs") or [])          # the contact and bearing rows (nonlinear.Unilateral)
                rec.gnl = k.get("geometry") == "nonlinear"
                rec.element, rec.ngp = k.get("element"), k.get("ngp", 4)
                hist = getattr(on, "want_hist", False)

                def wrapped(s, u, state, reinf, *more):
                    t_h = time.perf_counter()
                    rec.add(u, reinf)
                    stop = on(s, u, state, reinf, *more)
                    rec.hook_seconds = getattr(rec, "hook_seconds", 0.0) + time.perf_counter() - t_h   # recorder + nlrun's step hook (fields, records)
                    if stop_drop and more and isinstance(more[-1], dict):                  # hist: the force and residual of the steps
                        h = more[-1]; F = float(h["reaction"][-1]); ok = float(h["resid"][-1]) <= NO_EQUILIBRIUM
                        if ok:
                            rec.peak = max(getattr(rec, "peak", 0.0), F)
                        if ok and F < stop_drop * getattr(rec, "peak", F):
                            rec.failed = True
                            return True                                                  # past the peak, the capacity gone (rupture or crushing)
                    return stop
                wrapped.want_hist = hist
                k["on_step"] = wrapped
            return orig(*a, **k)
        cws = nlm.concrete_work_split

        def work_split(*a, **k):                          # a diagnostic of every step (the work of the concrete in tension and in compression):
            try:                                          # on a degenerate state (non-finite stresses) it is NaN instead of ending the run, which
                return cws(*a, **k)                       # then stops by its own rule (steps without equilibrium) with its converged steps kept
            except Exception:                             # (DoE row 4f41cbdd4b, 20 Nov 2026: "Eigenvalues did not converge")
                return float("nan"), float("nan")
        nlm.solve = solve; nlm.concrete_work_split = work_split
        try:
            yield
        finally:
            nlm.solve = orig; nlm.concrete_work_split = cws
    return cm()


def _keep_linear(results, case, fd: Path) -> str:
    """The linear state in the layout of an nlrun (skin.npz, steps.npz with one step)."""
    import numpy as np
    fd.mkdir(parents=True, exist_ok=True)
    np.savez(fd / "skin.npz", nodes=results.nodes, tris=results.tris, tri_module=results.tri_module, tri_facet=results.tri_facet,
             mesh_edges=getattr(results, "mesh_edges", np.zeros((0, 2), int)))
    f = {k: np.asarray(v["values"], np.float32)[None] for k, v in case.fields.items()
         if not (k.startswith("u_") or k == "|u|") and np.ndim(v.get("values")) == 1 and len(v["values"]) == len(results.nodes)}
    np.savez(fd / "steps.npz", u=np.asarray(case.u, np.float32)[None], **f)
    return str(fd)


#: the environment of fesolver for the two versions of a simulation (user, 28 Nov 2026: "complete on CPU or complete on GPU"):
#: "gpu" = combo D1 of the H100 runs (PhD/15_GPU_FEM/cluster/tailored_job2_runs_claix.sh), FE_STRUCT_MIN_DOFS=0 so that a small model
#: takes the device path too; "cpu" = the switches of the device path off (CHOLMOD on the CPU)
DEVICE_ENV = {
    "cpu": dict(FE_DEVICE="cpu", FE_LINSOLVE="direct"),
    "gpu": dict(FE_LINSOLVE="cudss", FE_DEVICE="gpu", FE_WARP_DEVICE="cuda", FE_DEVICE_SOLVER="direct", FE_DEVICE_OP="assembled",
                FE_DEVICE_PRECISION="fp64", FE_STRUCT_MIN_DOFS="0"),
}


def run_design(d: Design, solver: Solver, work: str, threads: int = 1, fields_dir: str | None = None, case_fn=None) -> dict:
    """Solve one design; runs in a worker process with its share of the cores (set before numba is imported). ``case_fn(solver, name)``
    builds the case instead of geometry.case_of (the DoE of the surrogate: wbpipe.doe_fe.doe_case with the row bound)."""
    for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(threads)
    os.environ.update(DEVICE_ENV[getattr(solver, "device", "cpu")])   # the CPU or the GPU-only path of fesolver (28 Nov 2026)
    from .geometry import case_of
    t0 = time.time()
    name = f"design_{d.uid}"
    out = dict(uid=d.uid, law=solver.law, ok=False)
    make = case_fn or (lambda s_, n_: case_of(d, s_, n_))
    try:
        case = make(solver, name)
        if solver.law == "linear":
            from fesolver.run import run_case
            r = run_case(case, out_dir=None, verbose=False, write_html=False)
            disp = next(c for c in r.cases if c.name == "displacement")
            sc = _scalars(disp)
            out.update(ok=True, F_kN=float(sc["F_cr"]), w_mm=float(sc["w"]), response="F_cr",
                       nodes=int(r.meta["mesh"]["nodes"]), tets=int(r.meta["mesh"].get("tets", r.meta["mesh"].get("elements", 0))))
            if solver.fields and fields_dir:
                out["fields"] = _keep_linear(r, disp, Path(fields_dir))
        elif solver.law == "elastic":                          # linear concrete, rovings with rupture (wbpipe.elastic)
            from fesolver.nlrun import run_nl
            from .elastic import elastic_law, first_cracking, first_rupture, post_schedule
            an = case["analysis"]
            # part 1: two linear steps -> k, F_cr, the first rupture
            rec = _StepRecorder(an["f_t"], an["E"])
            rec.keep_strains = True
            rec.crack_plates = False
            with elastic_law(), _recording(rec, 0.0):
                run_nl(case, work, verbose=False)
            meta1 = json.loads((Path(work) / f"{name}_nl_meta.json").read_text())
            c1 = meta1["curve"]
            F1 = [f / 1000.0 for f in c1["F"]]
            fc = first_cracking(c1["w"][-2:], F1[-2:], rec.strains[-2:], float(an["f_t"]), float(an["E"]))
            eps_pieces = [1e-3 * q["eps"].astype(float) for q in rec.rov[-2:]]          # the recorder keeps the piece strains in permille
            fr = first_rupture(c1["w"][-2:], F1[-2:], eps_pieces, float(an["f_ru"]), float(an["E_r"]))
            out.update(k_kN_mm=fc["k_kN_mm"], F_cr_kN=fc["F_cr_kN"], w_cr_mm=fc["w_cr_mm"], eps_1_max=fc["eps_1_max_step2"],
                       F_ru_kN=fr["F_ru_kN"], w_ru_mm=fr["w_ru_mm"], setup_seconds=float(meta1.get("setup_seconds", 0.0)),
                       linsolve=os.environ.get("FE_LINSOLVE", "direct"))       # direct (CHOLMOD, CPU) or cudss (GPU): same equations
            if fc.get("note"):
                out["note"] = fc["note"]
            # part 2: one step to just below w_ru (linear up to there), then the steps past the rupture, ended at the drop of the force
            w_end, load_steps = post_schedule(fr["w_ru_mm"])
            case2 = make(solver.model_copy(update=dict(w_imposed=w_end)), name)
            case2["analysis"]["load_steps"] = load_steps
            rec2 = _StepRecorder(an["f_t"], an["E"])
            rec2.crack_plates = False
            with elastic_law(), _recording(rec2, solver.stop_drop):
                run_nl(case2, work, verbose=False)
            meta = json.loads((Path(work) / f"{name}_nl_meta.json").read_text())
            c = meta["curve"]
            eq = [i for i, r in enumerate(c["resid"]) if r <= NO_EQUILIBRIUM]
            if not eq:
                raise RuntimeError("no load step in equilibrium past the rupture")
            i = max(eq, key=lambda k: c["F"][k])
            out.update(ok=True, F_kN=c["F"][i] / 1000.0, w_mm=c["w"][i], response="F_max (linear concrete, roving rupture)",
                       step_Fmax=i + 1, last_equilibrium=max(eq) + 1, steps_run=len(c["F"]), w_end=w_end,
                       failed=bool(getattr(rec2, "failed", False) or meta.get("stop_reason")), broken_end=int(c["broken"][-1]),
                       nodes=int(meta["nodes"]), tets=int(meta["tets"]),
                       curve=dict(w=c["w"], F_kN=[f / 1000.0 for f in c["F"]], resid=c["resid"], broken=c["broken"],
                                  eps_r=c["eps_r"], eps_c=c["eps_c"], iters=c["iters"]),
                       linear_steps=dict(w=c1["w"], F_kN=F1))
            for f in Path(work).glob(f"{name}_*"):
                if f.suffix in (".npz", ".html") or f.name.endswith("_results.json") or f.name.endswith("_results_lite.json"):
                    f.unlink()
        else:
            from fesolver.nlrun import run_nl
            an = case["analysis"]
            w_imp, n_st = solver.w_imposed, solver.n_steps
            while True:                                        # solved again with w_growth times the deflection while it has not failed, up to w_max
                rec = _StepRecorder(an["f_t"], an["E"])
                with _recording(rec, solver.stop_drop):
                    run_nl(case, work, verbose=False)
                meta0 = json.loads((Path(work) / f"{name}_nl_meta.json").read_text())
                failed = getattr(rec, "failed", False) or bool(meta0.get("stop_reason"))
                if failed or not solver.w_max or w_imp >= solver.w_max - 1e-9:
                    break
                dw = w_imp / n_st                                # the step size stays, w grows by w_growth (capped at w_max)
                w_imp = min(solver.w_max, w_imp * solver.w_growth); n_st = int(round(w_imp / dw)); w_imp = n_st * dw
                case = make(solver.model_copy(update=dict(w_imposed=w_imp, n_steps=n_st)), name)
                an = case["analysis"]
            out.update(failed=failed, w_end=w_imp)
            meta = json.loads((Path(work) / f"{name}_nl_meta.json").read_text())
            c = meta["curve"]
            eq = [i for i, r in enumerate(c["resid"]) if r <= NO_EQUILIBRIUM]
            if not eq:
                raise RuntimeError("no load step in equilibrium")
            i = max(eq, key=lambda k: c["F"][k])
            out.update(ok=True, F_kN=c["F"][i] / 1000.0, w_mm=c["w"][i], response="F_max", step_Fmax=i + 1,
                       last_equilibrium=max(eq) + 1, steps_run=len(c["F"]), nodes=int(meta["nodes"]), tets=int(meta["tets"]),
                       curve=dict(w=c["w"], F_kN=[f / 1000.0 for f in c["F"]], resid=c["resid"]),
                       limits=dict(eta_c=[e / meta["eps_c1"] for e in c["eps_c"]],                       # crushing at 1
                                   u_r=[e * meta["analysis"]["E_r"] / meta["analysis"]["f_ru"] for e in c["eps_r"]],   # rupture at 1
                                   broken=c["broken"], eps_c1=meta["eps_c1"], f_ru=meta["analysis"]["f_ru"]))
            sens = getattr(solver, "sensitivity", None)
            if sens is not None and sens.method != "off":        # the design sensitivities (user, 29 Nov 2026: "it should be already
                from fesolver.sensitivity import design_sensitivity   # integrated in the workflow"): fesolver/sensitivity.py
                try:
                    out["sensitivity"] = design_sensitivity(case, meta, list(sens.params), sens.method, sens.delta, sens.delta_flat,
                                                            sens.half, work)
                except Exception as e:                           # recorded; the design's own result stands
                    out["sensitivity"] = dict(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=4))
            if solver.fields and fields_dir:
                w, fd = Path(work), Path(fields_dir)
                fd.mkdir(parents=True, exist_ok=True)
                os.replace(w / f"{name}_nl_skin.npz", fd / "skin.npz")           # the raw fields are the result; the web page
                os.replace(w / f"{name}_nl_steps.npz", fd / "steps.npz")         # is made from them in the web stage
                out["fields"] = str(fd)
                out["rovings"] = rec.save(fd, an["A_warp"])
                out["crack_dirs"] = 3
            for f in Path(work).glob(f"{name}_*"):                # the solver's own copies (results JSON, explorer page) go
                if f.suffix in (".npz", ".html") or f.name.endswith("_results.json") or f.name.endswith("_results_lite.json"):
                    f.unlink()
    except Exception as e:                                             # recorded, the campaign goes on
        out.update(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=4))
    out["seconds"] = round(time.time() - t0, 1)
    return out


def run_stage(designs: list[Design], solver: Solver, stage_dir: Path, log=print, material: str = "wb20") -> list[dict]:
    """Solve what is not on disk yet (plan), return every result in the order of the designs. The local executor: a process pool
    on this machine; the Slurm executor (wbpipe.slurm) runs the same run_design + record per array task."""
    code, todo, results = plan(designs, solver, stage_dir, material)
    work = stage_dir / "work"; work.mkdir(exist_ok=True)
    log(f"solver: {len(designs)} designs, {len(designs) - len(todo)} on disk, {len(todo)} to run "
        f"(law {solver.law}, l_e {solver.mesh_size} mm, {solver.processes} processes, fesolver {code})")
    t0 = time.time()
    if todo:
        procs = min(solver.processes, len(todo))
        threads = max(1, (os.cpu_count() or 1) // procs)
        with ProcessPoolExecutor(max_workers=procs) as pool:
            futs = {pool.submit(run_design, d, solver, str(work), threads, str(stage_dir / "fields" / d.uid)): (d, f, st) for d, f, st in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                d, f, st = futs[fut]
                r = record(fut.result(), f.stem.split("_", 1)[1], code, st)
                f.write_text(json.dumps(r, indent=1))
                results[d.uid] = r
                state = f"F = {r['F_kN']:.3f} kN" if r["ok"] else f"FAILED ({r['error'][:80]})"
                log(f"  [{hms(time.time() - t0)}] {n}/{len(todo)} design {d.uid}: {state}, {hms(r['seconds'])}")
    return [results[d.uid] for d in designs]


def record_case(case_path: str, out_dir: str) -> str:
    """A case of the solver (fesolver.nlrun) run through the step recorder: the run itself as nlrun writes it, and beside it
    <name>_rec_rovings.npz, <name>_rec_cracks.npz, <name>_rec_contact.npz (the interface) for the page (wbpipe.library).

        python -m wbpipe record simulations/_queue_nopad/<case>.json --out ../10_Modeling/simulations"""
    import tempfile
    import shutil
    from fesolver.nlrun import run_nl
    case = json.loads(Path(case_path).read_text())
    an = case["analysis"]; name = case.get("name", "case"); out = Path(out_dir)
    rec = _StepRecorder(an["f_t"], an["E"])
    with _recording(rec, 0.0):
        run_nl(case, str(out), verbose=True)
    tmp = Path(tempfile.mkdtemp())
    rec.save(tmp, an["A_warp"])
    for k in ("rovings", "cracks"):
        if (tmp / f"{k}.npz").exists():
            shutil.move(str(tmp / f"{k}.npz"), str(out / f"{name}_rec_{k}.npz"))   # move, not os.replace: the temp folder can be on another disk (cluster nodes)
    rec.save_contact(out / f"{name}_rec_contact.npz")
    mp = out / f"{name}_nl_meta.json"                                   # the recorder's time in the run's record: the solve alone is seconds - record_seconds
    if mp.exists():
        try:
            m = json.loads(mp.read_text()); m["record_seconds"] = float(getattr(rec, "seconds", 0.0)); m["hook_seconds"] = float(getattr(rec, "hook_seconds", 0.0)); mp.write_text(json.dumps(m))
        except Exception:
            pass
    return name
