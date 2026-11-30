"""B8 / C validation, linear elastic: the WB1.0 module (TMSE solid of the package, single module) on gmsh TET10 (mesh.py,
the reference) and on the swept Hex20 mesh (swept_mesh.py + hex20.py), same supports, same load, same solver.

Problem: module 0 of the package (kind TMSE, a 250, b 403.75, c 161.25, e_x 71.5, e_y 0, gamma 0.583, h 15), the four
end walls x = +-509.6 clamped (u = 0), plan load q = 0.005 N/mm^2 on every upper face (traction (0, 0, -q |n_z|) per
facet area, as run.load_vector "plan_load"), E 23800 MPa, nu 0.2, no self-weight.  Output: u_z at the load point (the
top vertex of the module centre, a node of both meshes), max |u|, total reaction, DOFs, nnz(K), times per stage.

Run from PhD/10_Modeling:  ../../Parametrization/bin/python outputs/swept_mesh/validate_wb10.py [--quick]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from fesolver import elements as el                    # noqa: E402
from fesolver import hex20 as hx                       # noqa: E402
from fesolver import swept_mesh as sm                  # noqa: E402
from fesolver.geometry import assembly_solids, build_module   # noqa: E402
from fesolver.mesh import mesh_assembly                 # noqa: E402

WB10 = dict(a=250.0, b=403.75, c=161.25, e_x=71.5, e_y=0.0, gamma=0.583, h=15.0)
E, NU, Q = 23800.0, 0.2, 0.005


def hms(t):
    t = int(round(t))
    return f"{t // 3600}h{(t % 3600) // 60:02d}m{t % 60:02d}s"


def module(kind="TMSE"):
    s = assembly_solids(build_module(WB10), kind, [])[0]
    n = np.asarray(s["normals"])
    walls = [f for f in range(len(n)) if abs(abs(n[f, 0]) - 1) < 1e-6 and s["areas"][f] > 1000]
    upper = [f for f in range(len(n)) if n[f, 2] > 1e-3]
    X = np.asarray(s["X"])
    c = [i for i in range(len(X)) if abs(X[i, 0]) < 1e-6 and abs(X[i, 1]) < 1e-6]
    point = X[max(c, key=lambda i: X[i, 2])]
    return s, walls, upper, point


def cholesky(Kr):
    from cholespy import CholeskySolverD, MatrixType
    C = Kr.tocoo()
    S = CholeskySolverD(Kr.shape[0], C.row.astype(np.int32), C.col.astype(np.int32), C.data.astype(np.float64), MatrixType.COO)

    def solve(b):
        x = np.zeros(Kr.shape[0])
        S.solve(np.ascontiguousarray(b, dtype=np.float64), x)
        return x
    return solve


def run_tet10(l_e, kind="TMSE"):
    s, walls, upper, point = module(kind)
    t0 = time.perf_counter()
    mesh = mesh_assembly([s], l_e)
    t1 = time.perf_counter()
    nodes, tets = mesh.nodes, mesh.tets
    K = el.stiffness(nodes, tets, E, NU)
    f = np.zeros(3 * len(nodes))
    for fi in upper:
        el.facet_traction(nodes, mesh.facet_tris[(0, fi)], [0.0, 0.0, -Q * abs(s["normals"][fi][2])], f)
    fixed_n = np.unique(np.concatenate([mesh.facet_tris[(0, fi)].ravel() for fi in walls]))
    fixed = (3 * fixed_n[:, None] + np.arange(3)).ravel()
    keep = np.setdiff1d(np.arange(3 * len(nodes)), fixed)
    Kr = K[keep][:, keep]
    t2 = time.perf_counter()
    solve = cholesky(Kr)
    u = np.zeros(3 * len(nodes))
    u[keep] = solve(f[keep])
    t3 = time.perf_counter()
    return _result("TET10", l_e, None, s, nodes, len(tets), K, u, f, fixed, point, (t0, t1, t2, t3), Kr)


def run_hex20(l_e, n_layers=2, kind="TMSE", vtk=None, n_gauss=3):
    s, walls, upper, point = module(kind)
    t0 = time.perf_counter()
    mesh = sm.mesh_assembly_swept([s], l_e, n_layers=n_layers)
    t1 = time.perf_counter()
    nodes, hexes = mesh.nodes, mesh.hexes
    K = hx.stiffness(nodes, hexes, E, NU, n_gauss=n_gauss)
    f = np.zeros(3 * len(nodes))
    for fi in upper:
        hx.surface_traction(nodes, mesh.facet_quads[(0, fi)], [0.0, 0.0, -Q * abs(s["normals"][fi][2])], f)
    fixed_n = np.unique(np.concatenate([mesh.facet_quads[(0, fi)].ravel() for fi in walls]))
    fixed = (3 * fixed_n[:, None] + np.arange(3)).ravel()
    rows = sm.tie_constraints(nodes, mesh.ties)
    T, keep = sm.reduction(len(nodes), rows, fixed)
    Kr = (T.T @ K @ T).tocsr()
    t2 = time.perf_counter()
    solve = cholesky(Kr)
    u = T @ solve(T.T @ f)
    t3 = time.perf_counter()
    out = _result("HEX20", l_e, n_layers, s, nodes, len(hexes), K, u, f, fixed, point, (t0, t1, t2, t3), Kr)
    out.update(n_gauss=n_gauss, n_ties=len(rows), sj_min=mesh.quality["sj_min"], sj_mean=mesh.quality["sj_mean"],
               n_collapsed=mesh.quality["n_collapsed"])
    if vtk:
        U = u.reshape(-1, 3)
        sm.write_vtk(vtk, nodes, hexes, cell_data=dict(scaled_jacobian=mesh.parts[0]["quality"]["per_element"],
                                                        cell=mesh.parts[0]["hex_cell"], layer=mesh.parts[0]["hex_layer"]),
                     point_data=dict(u=U, u_mag=np.linalg.norm(U, axis=1)))
    return out


def _result(name, l_e, layers, s, nodes, n_el, K, u, f, fixed, point, t, Kr):
    t0, t1, t2, t3 = t
    U = u.reshape(-1, 3)
    i = int(np.argmin(np.linalg.norm(nodes - point, axis=1)))
    assert np.linalg.norm(nodes[i] - point) < 1e-6, "the load point is no node"
    r = K @ u - f
    return dict(element=name, l_e=l_e, layers=layers, n_el=int(n_el), dofs=int(3 * len(nodes)), dofs_free=int(Kr.shape[0]),
                nnz=int(K.nnz), nnz_r=int(Kr.nnz), u_z_point=float(U[i, 2]), u_max=float(np.linalg.norm(U, axis=1).max()),
                R_z=float(r[fixed][2::3].sum()), F_z=float(f[2::3].sum()),
                t_mesh=t1 - t0, t_asm=t2 - t1, t_solve=t3 - t2, t_total=t3 - t0)


def run_case_check(l_e):
    """The same problem through run.run_case (the solver's own path, TET10) as a check of run_tet10."""
    from fesolver.run import run_case
    s, walls, upper, point = module()
    case = dict(name=f"wb10_single_le{l_e:g}", kind="TMSE", parameters=WB10, assembly=[], mesh_size=l_e, self_weight=False,
                supports=[dict(module=0, facet=f, directions=["x", "y", "z"]) for f in walls],
                loads=[dict(type="plan_load", q=Q, facets=[[0, f] for f in upper])],
                material=dict(E_c=E, nu_c=NU, include=False), solver="cholesky")
    res = run_case(case, out_dir=str(HERE / "run_case"), verbose=False, write_html=False)
    i = int(np.argmin(np.linalg.norm(res.nodes - point, axis=1)))
    c = next(c for c in res.cases if c.name == "plan_load")
    return float(c.u[i, 2]), float(np.linalg.norm(res.nodes[i] - point))


def main(quick=False):
    """Pairs at the same element size l_e, Hex20 then TET10 back to back (other jobs may run on the machine at the same
    time), then the Hex20 extras (coarser, finer, layers); the JSON is rewritten after every run."""
    pairs = [30.0, 20.0] if quick else [40.0, 30.0, 20.0, 15.0, 10.0]
    extras = [] if quick else [(60.0, 2, 2), (7.5, 2, 2), (15.0, 1, 2), (15.0, 3, 2), (15.0, 4, 2), (15.0, 4, 3)]
    rows, check = [], {}
    out = HERE / ("validation_wb10_quick.json" if quick else "validation_wb10.json")

    def log(r):
        rows.append(r)
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        out.write_text(json.dumps(dict(rows=rows, run_case_check=check), indent=1))
    for l_e in pairs:                                                 # back to back: Hex20, Hex20R, TET10 at the same l_e
        log(run_hex20(l_e, 2, vtk=str(HERE / f"wb10_tmse_hex20_le{l_e:g}.vtk") if l_e in (30.0, 10.0) else None))
        log(run_hex20(l_e, 2, n_gauss=2))
        log(run_tet10(l_e))
    for l_e, nl, ng in extras:
        log(run_hex20(l_e, nl, n_gauss=ng))
    uz_rc, d_rc = run_case_check(30.0)
    check.update(run_case_u_z_point=uz_rc, run_case_point_offset=d_rc,
                 run_tet10_u_z_point=next(r["u_z_point"] for r in rows if r["element"] == "TET10" and r["l_e"] == 30.0))
    out.write_text(json.dumps(dict(rows=rows, run_case_check=check), indent=1))
    print("run_case check", check)
    return rows, check


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
