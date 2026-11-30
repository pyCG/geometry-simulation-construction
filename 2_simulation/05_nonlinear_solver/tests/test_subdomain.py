"""Modules as subdomains (fesolver.subdomain, plan item F2): the primal Schur complement method over the bodies gives the
monolithic linear solve of fesolver.run (assemble_and_factor + solve_load) to 1e-8 in the displacements and the reactions,
with bonded ties between non-matching meshes (foreign master dofs), floating bodies (no support: the rigid-body coarse
space), the closed interface springs of a conforming mesh and the subdomains in worker processes."""
import numpy as np
import pytest

from boxes import box, facet_with_normal
from fesolver import subdomain as sd
from fesolver.geometry import touching_facets
from fesolver.mesh import AssemblyMesh, mesh_assembly, mesh_solid

E, NU, RHO = 30000.0, 0.2, 2.4e-6
TOL = 1e-8


def _stack3(la=(9.0, 6.0, 11.0)):
    """Three boxes stacked in z, meshed on their own (non-matching facets): A on the ground, B on A, C on B (B and C float)."""
    S = [box(0, 0, 60, 0, 30, 0, 12), box(1, 10, 50, 0, 30, 12, 24), box(2, 15, 45, 5, 25, 24, 36)]
    parts = [mesh_solid(s, l) for s, l in zip(S, la)]
    nodes, nm, tets, tm, ft, es, off = [], [], [], [], {}, {}, 0
    for k, (n, t, f, e) in enumerate(parts):
        nodes.append(n); nm.append(np.full(len(n), k)); tets.append(t + off); tm.append(np.full(len(t), k))
        ft.update({(k, q): v + off for q, v in f.items()}); es.update({(k, a, b): v + off for (a, b), v in e.items()})
        off += len(n)
    mesh = AssemblyMesh(np.vstack(nodes), np.concatenate(nm), np.vstack(tets), np.concatenate(tm), ft, es, S, 9.0)
    return S, mesh


def _loads(S, mesh):
    from fesolver.run import load_vector
    by = {s["index"]: s for s in S}
    top = facet_with_normal(S[2], [0, 0, 1])
    f = load_vector({"type": "traction", "p": [0.02, 0.0, -0.05], "facets": [[2, top]]}, mesh, by, RHO)
    return f + load_vector({"type": "self_weight"}, mesh, by, RHO)


@pytest.fixture(scope="module")
def stack_model():
    S, mesh = _stack3()
    by = {s["index"]: s for s in S}
    sup = [{"module": 0, "facet": facet_with_normal(S[0], [0, 0, -1]), "directions": ["x", "y", "z"]}]
    return sd.model(mesh, by, touching_facets(S), sup, _loads(S, mesh), E, NU, tie="nts")


@pytest.fixture(scope="module")
def stack_reference(stack_model):
    u, R, info = sd.monolithic(stack_model)
    return u, R


def _err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_schur_nn_equals_monolithic_with_floating_bodies(stack_model, stack_reference):
    u0, R0 = stack_reference
    u, R, info = sd.substructured(stack_model, "nn", "floating")
    kern = {s["sid"]: s["kernel"] for s in info["subdomains"]}
    assert kern == {0: 0, 1: 6, 2: 6}                                     # B and C carry no support: six rigid modes each
    assert info["n_coarse"] == 12 and info["n_gamma"] > 0
    assert _err(u, u0) < TOL and _err(R, R0) < TOL
    assert abs(R[2::3].sum() + stack_model["f"][2::3].sum()) < 1e-8 * abs(stack_model["f"][2::3].sum())   # equilibrium in z
    assert info["iterations"] < 60


@pytest.mark.parametrize("precond, coarse, weights", [("nn", "all", "stiffness"), ("nn", "floating", "owner"), ("lumped", "floating", "stiffness"),
                                                      ("jacobi", "floating", "stiffness"), ("none", "floating", "stiffness")])
def test_every_preconditioner_reaches_the_same_solution(stack_model, stack_reference, precond, coarse, weights):
    u0, R0 = stack_reference
    u, R, info = sd.substructured(stack_model, precond, coarse, weights=weights)
    assert _err(u, u0) < TOL and _err(R, R0) < TOL


def test_the_nn_preconditioner_needs_fewer_iterations(stack_model):
    it = {p: sd.substructured(stack_model, p, "floating")[2]["iterations"] for p in ("nn", "jacobi")}
    assert it["nn"] < it["jacobi"]


def test_worker_processes_give_the_serial_solution(stack_model, stack_reference):
    u0, R0 = stack_reference
    u, R, info = sd.substructured(stack_model, "nn", "floating", workers=2)
    assert info["workers"] == 2 and _err(u, u0) < TOL and _err(R, R0) < TOL


def test_imposed_displacement_is_carried_by_g(stack_model):
    """An imposed displacement on the top of C (g != 0 enters the right-hand sides of every subdomain)."""
    S, mesh = _stack3()
    by = {s["index"]: s for s in S}
    sup = [{"module": 0, "facet": facet_with_normal(S[0], [0, 0, -1]), "directions": ["x", "y", "z"]}]
    pres = {"type": "displacement", "u": [0, 0, -0.1], "directions": ["z"], "facets": [[2, facet_with_normal(S[2], [0, 0, 1])]], "edges": []}
    m = sd.model(mesh, by, touching_facets(S), sup, _loads(S, mesh), E, NU, tie="nts", prescribed=pres)
    assert np.any(m["sysm"]["g"])
    u0, R0, _ = sd.monolithic(m)
    u, R, info = sd.substructured(m, "nn", "floating")
    assert _err(u, u0) < TOL and _err(R, R0) < TOL


def _spring_model(k_t):
    from fesolver.constraints import interface_contact
    from fesolver.run import load_vector
    A, B = box(0, 0, 40, 0, 40, 0, 20), box(1, 10, 55, 5, 35, 20, 35)
    for s in (A, B):
        s["conforming"] = True
    mesh = mesh_assembly([A, B], 8.0)
    by = {0: A, 1: B}
    springs = sd.spring_data(interface_contact(mesh, by, bonded=set()), 2.0e4, k_t)
    f = load_vector({"type": "traction", "p": [0.01, 0.0, -0.05], "facets": [[1, facet_with_normal(B, [0, 0, 1])]]}, mesh, by, RHO)
    sup = [{"module": 0, "facet": facet_with_normal(A, [0, 0, -1]), "directions": ["x", "y", "z"]}]
    return sd.model(mesh, by, touching_facets([A, B]), sup, f, E, NU, tie={"default": "contact"}, springs=springs)


@pytest.mark.skip(reason="needs a mesh conforming across the bodies (coincident node pairs of the common face); the solver's only mesher "
                         "since 27 Nov 2026, the swept one, meshes every body on its own (node-to-surface interfaces)")
@pytest.mark.parametrize("precond", ["nn", "bddc", "jacobi"])
def test_closed_interface_springs_on_a_conforming_mesh(precond):
    """Two bodies of one conforming mesh joined only by the interface elements of their common face (closed: k_n normal,
    k_t in the plane), split into two springs of 2k in series with a shared virtual dof: the upper body B floats in its
    local Neumann problem (six rigid modes), the solution is that of K + K_x."""
    m = _spring_model(2.0e3)
    u0, R0, _ = sd.monolithic(m)
    u, R, info = sd.substructured(m, precond, "floating", weights="owner", n_primal=8)
    assert {s["sid"]: s["kernel"] for s in info["subdomains"]} == {0: 0, 1: 6}
    assert info["n_gamma"] == 3 * m["n_springs"]                       # the virtual dofs are the interface
    assert info["converged"] and _err(u, u0) < TOL and _err(R, R0) < TOL


def test_bddc_on_ties_with_floating_bodies(stack_model, stack_reference):
    """BDDC (the primal counterpart of FETI-DP): primal interface nodes fixed in the local problems, coarse problem on them."""
    u0, R0 = stack_reference
    u, R, info = sd.substructured(stack_model, "bddc", weights="owner", n_primal=12)
    assert info["n_primal_dofs"] > 0 and info["converged"] and _err(u, u0) < TOL and _err(R, R0) < TOL


@pytest.mark.skip(reason="the case cases/TMSE_1x1_plan_load.json is the default catalogue module (c = 150, curved): its end walls are "
                         "tilted 9.3 deg, which the swept mesher (the only mesher since 27 Nov 2026) cannot follow, and its loads name the "
                         "facets of that geometry; a flat-foldable unit case is needed")
def test_unit_case_of_the_package():
    """The 1 x 1 unit (five TMSE modules, bonded node to surface, the centre module floating) of cases/, coarse mesh. The
    modules are folded plates stacked face to face: the interface is the whole stacked facets and the Schur complement is
    ill conditioned (bending of thin plates), the balancing Neumann-Neumann preconditioner with the rigid-body coarse space
    does not reach 1e-12 in 3000 iterations here (the soft folding modes of the free centre module), the diagonal one does."""
    from pathlib import Path
    case = Path(sd.__file__).resolve().parent.parent / "cases" / "TMSE_1x1_plan_load.json"
    m = sd.linear_model(case, "tie", mesh_size=60.0, log=lambda *a, **k: None)
    u0, R0, _ = sd.monolithic(m)
    u, R, info = sd.substructured(m, "jacobi", "floating")
    assert info["converged"] and info["floating"] == 1 and _err(u, u0) < TOL and _err(R, R0) < TOL
    v, Rv, iv = sd.substructured(m, "bddc", weights="owner", n_primal=48)
    assert iv["converged"] and iv["iterations"] < info["iterations"] / 2 and _err(v, u0) < TOL and _err(Rv, R0) < TOL
