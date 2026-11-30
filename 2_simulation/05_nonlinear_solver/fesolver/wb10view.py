"""The WB1.0 module on the model of its ATENA run, for the 3-D view of the app (page /wb10, fesolver/app/wb10.html).

The runs are those of outputs/wb10_module.py (Cementitious2 and M7 on the mesh, the rovings, the supports and the load line of
WB1.0/wb_module.gid). A run writes outputs/wb10_module/<run>.json (the force against the deflection, the residual of every step)
and, for this view, simulations/wb10_module/<run>/mesh.npz and step_<s>.npz (wb10_module.view_mesh, wb10_module.solve). Nothing
is computed here, the page reads what the runs saved:

    listing()        the runs that kept their states: law, steps, state (done, running, stopped), time
    detail(run)      what does not change with the step: the nodes, the skin, its edges, the roving pieces, the supports and the
                     load line, the fields, the tests and the ATENA curve, the facts of the model
    curve(run)       what grows with the run: w, F, residual, broken pieces and the range of every field, per step
    step(run, k)     the state of step k as one float32 buffer: u (3 N), the fields of wb10_module.FIELDS (N each), the
                     displacement of both ends of every roving piece (6 P), its strain (P), broken or not (P)
"""
from __future__ import annotations

import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

SOLVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOLVER / "outputs"))                    # wb10_module: the runs, the ATENA curve, the tests
RUN = re.compile(r"^[a-z0-9_]+$")
#: the displacement fields, taken from u on the page: (unit, signed, label)
U_FIELDS = dict(u_z=("mm", True, "vertical displacement u_z"), u_abs=("mm", False, "displacement |u|"))
#: the page writes a key f_t as f with the subscript t; these keys are words


def _wb():
    import wb10_module as wb
    return wb


def _paths(run):
    if not RUN.match(run):
        raise FileNotFoundError(run)
    wb = _wb(); j, d = wb.OUT / (run + ".json"), wb.VIEW / run
    if not j.exists() or not (d / "mesh.npz").exists():
        raise FileNotFoundError("%s: no run of this name kept its states" % run)
    return j, d


def _state(wb, run, R):
    if R.get("done"):
        return "done"
    try:
        os.kill(int((wb.OUT / (run + ".pid")).read_text()), 0); return "running"
    except (OSError, ValueError):
        return "stopped"


def listing():
    wb = _wb(); out = []
    for d in sorted(wb.VIEW.glob("*/mesh.npz")) if wb.VIEW.exists() else ():
        run = d.parent.name; j = wb.OUT / (run + ".json")
        if not j.exists():
            continue
        R = json.loads(j.read_text()); n = min(len(R["w"]), len(list(d.parent.glob("step_*.npz"))))
        ok = wb._ok(R)[:n] if n else np.zeros(0, bool); F = np.array(R["F"][:n])
        out.append(dict(run=run, law=R["law"], name=R["name"], n_steps=R["n_steps"], substep=R.get("substep") or 0, steps=n, state=_state(wb, run, R),
                        within=int(ok.sum()), F_eq=float(F[ok].max()) if ok.any() else None, seconds=R.get("total_seconds", R["seconds"][-1] if R["seconds"] else 0.0)))
    out.sort(key=lambda r: (-r["n_steps"], r["law"]))
    return out


@lru_cache(maxsize=4)
def _mesh(path, mtime):
    import scipy.sparse as sp
    Z = np.load(path); M = {k: Z[k] for k in Z.files}
    P = len(M["pieces"])
    M["W"] = sp.csr_matrix((M["W_data"], M["W_indices"], M["W_indptr"]), shape=(2 * P, len(M["X"])))
    return M


@lru_cache(maxsize=1)
def _references():
    """The ATENA curve and the three tests, the tests thinned to 300 points each."""
    wb = _wb(); A = wb.atena(); out = dict(atena=dict(w=[0.0] + A["w"].round(4).tolist(), F=[0.0] + A["F"].round(4).tolist()), tests={})
    for name, (w, F, i) in wb.tests().items():
        k = np.unique(np.r_[np.linspace(0, len(w) - 1, 300).round().astype(int), i])
        out["tests"][name] = dict(w=w[k].round(4).tolist(), F=F[k].round(4).tolist(), w_R=float(w[i]), F_R=float(F[i]))
    return out


@lru_cache(maxsize=1)
def _roller():
    """The slope of the plane the support nodes slide on, |u_z / u_y| of the SUPPORT COMPLEX lines of the deck."""
    m = re.search(r"SUPPORT COMPLEX master node\s+\d+\s+DOF\s+2\s+\*\s+(\S+)", (_wb().DECK / "wb_module.inp").read_text(errors="ignore"))
    return abs(float(m.group(1)))


def _arrows(M, R):
    """The boundary conditions as the page draws them, every arrow at its node and along the displacement it concerns. A support
    node cannot move along its arrow: the normal of the plane it slides on, (0, -c, 1) for u_z = c u_y, and x and y at the two
    held nodes. A loaded node is moved along its arrow, -z. Every third node of a support line and every fifth of the load line
    carry an arrow, the ends of the lines always."""
    X = M["X"]; rl = M["rollers"]; cf = dict(zip(rl.tolist(), M["roller_cf"].tolist())); c = float(np.abs(M["roller_cf"]).max()) if len(rl) else 0.0
    pick = lambda ids, k: [int(q) for q in (lambda o: np.unique(np.r_[o[::k], o[-1:]]))(ids[np.argsort(X[ids][:, 0])])]     # noqa: E731
    out = []
    for sgn in (-1.0, 1.0):                                                          # the two lines, by the sign of their coefficient
        side = rl[np.sign(M["roller_cf"]) == sgn]
        out += [dict(node=q, dir=(np.array([0.0, -cf[q], 1.0]) / np.hypot(cf[q], 1.0)).tolist(), kind="roller") for q in pick(side, 3)]
    for q in M["fixed"]:
        out += [dict(node=int(q), dir=[1.0, 0.0, 0.0], kind="held"), dict(node=int(q), dir=[0.0, 1.0, 0.0], kind="held")]
    out += [dict(node=q, dir=[0.0, 0.0, -1.0], kind="load") for q in pick(M["load"], 5)]
    return dict(arrows=out, legend=[
        dict(kind="roller", text="support, %d nodes: no displacement along the arrow, free across it (u_z = ∓%.4f u_y)" % (len(rl), c)),
        dict(kind="held", text="held, %d nodes: u_x = u_y = 0" % len(M["fixed"])),
        dict(kind="load", text="imposed displacement, %d nodes: u_z = −w, up to %g mm" % (len(M["load"]), R["w_imposed"]))])


def detail(run):
    j, d = _paths(run); wb = _wb()
    R = json.loads(j.read_text()); M = _mesh(str(d / "mesh.npz"), (d / "mesh.npz").stat().st_mtime); X = M["X"]
    line = lambda ids: X[ids][np.argsort(X[ids][:, 0])].round(2).tolist()          # noqa: E731  the nodes of a line, along x
    rl = M["rollers"]; c, r, m = R["concrete"], R["rovings"], R["material"]
    areas = sorted({round(float(a), 2) for a in np.unique(M["piece_area"])})
    fields = [dict(key=k, unit=u, signed=s, label=l) for k, (u, s, l) in {**wb.FIELDS, **U_FIELDS}.items()]
    law = dict(c2="Cementitious2, the constants of the deck", m7="M7, k₁, c₁₇, h₀ fitted at the bands %s mm" % ", ".join("%g" % h for h in m.get("knots", [])))[R["law"]]
    return dict(
        run=run, law=R["law"], name=R["name"], n=int(len(X)), pieces_n=int(len(M["pieces"])), layout=["u"] + list(wb.FIELDS) + ["piece_u", "er", "broken"],
        nodes=X.round(2).ravel().tolist(), tris=M["tris"].ravel().tolist(), edges=M["edges"].ravel().tolist(), mesh_edges=M["mesh_edges"].ravel().tolist(),
        pieces=M["pieces"].round(2).ravel().tolist(), fields=fields, eps_ru=r["f_ru"] / r["E_r"],
        supports=[line(rl[X[rl][:, 1] < 0]), line(rl[X[rl][:, 1] > 0])], fixed=X[M["fixed"]].round(2).tolist(), load=line(M["load"]), A=X[int(M["A"])].round(2).tolist(),
        bc=_arrows(M, R),
        references=_references(),
        info=dict(material={"law": law, "E": "%.0f MPa" % c["E"], "f_t": "%.2f MPa" % c["f_t"], "f_c": "%.1f MPa" % c["f_c"], "G_F": "%.3f N/mm" % c["G_F"],
                            "E_r": "%.0f MPa" % r["E_r"], "f_ru": "%.0f MPa" % r["f_ru"]},
                  model={"mesh": "the ATENA task WB1.0/wb_module.gid", "nodes": "%d" % R["nodes"], "elements": "%d ten-node tetrahedra" % R["tets"],
                         "bands": "%.1f to %.1f mm" % (R["bands"][0], R["bands"][2]), "rovings": "%d segments, %s mm²" % (r["segments"], " and ".join("%g" % a for a in areas)),
                         "roving pieces": "%d embedded, %g mm" % (r["pieces"], wb.PIECE), "crack opening": "(ε₁ − f_t/E) h, with h the band of the element",
                         "fields": "the mean of the element, then the mean over the elements at a node"},
                  bc={"supports": "the lines y = ±%.1f mm on inclined rollers, u_z = ∓%.4f u_y (a plane at %.1f° to the horizontal), %d nodes" % (
                          abs(float(X[rl][:, 1].max())), _roller(), float(np.degrees(np.arctan(_roller()))), len(rl)),
                      "held": "u_x = u_y = 0 at %d nodes of the line y = 0" % len(M["fixed"]),
                      "load": "u_z = −%g mm on the line y = 0, x = %.0f to %.0f mm, %d nodes" % (R["w_imposed"], X[M["load"]][:, 0].min(), X[M["load"]][:, 0].max(), len(M["load"])),
                      "steps": "%d" % R["n_steps"] + (", a step that does not converge halved up to %d times" % R["substep"] if R.get("substep") else ""),
                      "limit": "residual %.0f %%, %d iterations" % (100 * R["tol"], R["max_iter"]),
                      "F, w": "the reaction of the load line, the deflection of the node A (%.1f, %.0f, %.0f)" % tuple(X[int(M["A"])])}))


def curve(run):
    j, d = _paths(run); wb = _wb()
    R = json.loads(j.read_text()); n = min(len(R["w"]), len(list(d.glob("step_*.npz"))))
    cut = lambda k: R[k][:n]                                                       # noqa: E731
    return dict(run=run, state=_state(wb, run, R), n_steps=R["n_steps"], steps=n, w=cut("w"), F=cut("F"), iters=cut("iters"), resid=cut("resid"), broken=cut("broken"),
                ok=wb._ok(R)[:n].tolist() if n else [], range={k: v[:n] for k, v in R.get("range", {}).items()}, tol=R["tol"],
                seconds=R.get("total_seconds", R["seconds"][n - 1] if n else 0.0))


def step(run, k):
    """The state of step k (from 0) as float32 bytes in the order of detail()['layout']."""
    j, d = _paths(run); wb = _wb()
    p = d / ("step_%03d.npz" % (int(k) + 1))
    if not p.exists():
        raise FileNotFoundError("%s: no step %d" % (run, int(k) + 1))
    M = _mesh(str(d / "mesh.npz"), (d / "mesh.npz").stat().st_mtime); Z = np.load(p)
    u = Z["u"].astype(np.float32)
    parts = [u.ravel()] + [Z[f].astype(np.float32) for f in wb.FIELDS] + [np.asarray(M["W"] @ u, np.float32).ravel(), Z["er"].astype(np.float32), Z["broken"].astype(np.float32)]
    return np.concatenate(parts).tobytes()
