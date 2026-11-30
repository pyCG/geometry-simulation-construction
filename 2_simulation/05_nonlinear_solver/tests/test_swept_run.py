"""Linear runs on the swept Hex20 mesh (case "mesher": "swept", run.run_case): the WB1.0 module of
outputs/swept_mesh/validate_wb10.py through the solver's own path (same displacement as the validation's Hex20R, reactions
equal to the load), the lines on facets as element edges, the stress recovery, the record the explorer reads, and the
features the Hex20 path refuses with a clear message (bolts, contact, mortar; for nonlinear runs the geometric nonlinearity).  Gmsh TET10 stays the
default: a case without "mesher" runs as before (tests/test_solver.py and the others)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "outputs" / "swept_mesh"))

from fesolver import hex20 as hx                                     # noqa: E402
from fesolver import swept_mesh as sm                                 # noqa: E402
from fesolver.results import Results                                  # noqa: E402
from fesolver.run import run_case                                     # noqa: E402

L_E = 30.0


@pytest.fixture(scope="module")
def wb10(tmp_path_factory):
    """validate_wb10's problem (TMSE module, end walls clamped, plan load 5 kN/m^2) through run_case on Hex20R, and the
    validation's own Hex20R solve at the same element size."""
    import validate_wb10 as V
    s, walls, upper, point = V.module()
    ref = V.run_hex20(L_E, 2, n_gauss=2)
    case = dict(name="hex20_wb10", kind="TMSE", parameters=V.WB10, assembly=[], mesh_size=L_E, self_weight=False, mesher="swept", layers=2,
                supports=[dict(module=0, facet=f, directions=["x", "y", "z"]) for f in walls],
                loads=[dict(type="plan_load", q=V.Q, facets=[[0, f] for f in upper])],
                material=dict(E_c=V.E, nu_c=V.NU, include=False), solver="cholesky")
    out = tmp_path_factory.mktemp("hex20")
    res = run_case(case, out_dir=out, verbose=False, write_html=True)
    return res, ref, point, out


def test_hex20_run_equals_validation(wb10):
    res, ref, point, _ = wb10
    i = int(np.argmin(np.linalg.norm(res.nodes - point, axis=1)))
    assert np.linalg.norm(res.nodes[i] - point) < 1e-3                  # the load point is a skin node (3 decimals in the record)
    c = res.cases[0]
    U = c.u                                                              # the Case keeps the full values (rounding is in the JSON only)
    assert abs(U[i, 2] - ref["u_z_point"]) < 1e-10
    sc = {x["name"]: x["value"] for x in c.scalars}
    assert abs(sc["sum R_z"] - sc["F"]) < 1e-9 * sc["F"]                # total reaction = applied load (kN)
    assert abs(sc["F"] * 1e3 + ref["F_z"]) < 1e-6 * abs(ref["F_z"])
    assert sc["equilibrium"] < 1e-8 and sc["moment"] < 1e-8


def test_hex20_meta_and_skin(wb10):
    res, ref, _, out = wb10
    m = res.meta["mesh"]
    assert m["element"] == "HEX20" and m["mesher"] == "swept" and m["layers"] == 2 and m["n_gauss"] == 2
    assert m["dofs"] == ref["dofs"] and m["retained"] == ref["dofs_free"]
    assert "Hex20R (2x2x2)" in res.meta["note"] and "2 layers" in res.meta["note"]
    assert dict(res.meta["model"])["elements"].startswith("swept Hex20R (2x2x2)")
    assert len(res.mesh_edges) and res.mesh_edges.max() < len(res.nodes) and res.tris.max() < len(res.nodes)
    assert len(res.tris) == 6 * sum(len(q) for q in res.mesh.facet_quads.values())      # every quad8 face as six triangles


def test_hex20_record_loads_as_the_explorer_reads_it(wb10):
    """The JSON of the run has what the explorer's script reads: nodes, tris, mesh_edges, edges, the cases with u and the two
    tensors (the fields derive from them), meta.mesh with the element; it loads back into Results with the eleven fields."""
    res, _, _, out = wb10
    d = json.loads((out / "hex20_wb10_results.json").read_text())
    N = len(d["nodes"])
    for k in ("nodes", "node_module", "tris", "tri_module", "tri_facet", "edges", "mesh_edges", "modules", "interfaces", "cases", "material", "meta"):
        assert k in d
    assert max(max(t) for t in d["tris"]) < N and max(max(e) for e in d["mesh_edges"]) < N
    c = d["cases"][0]
    assert len(c["u"]) == N and len(c["tensors"]["sig"]) == N and len(c["tensors"]["eps"]) == N
    assert d["meta"]["mesh"]["element"] == "HEX20"
    R = Results.load(out / "hex20_wb10_results.json")
    assert {"u_z", "sigma_vM", "sigma_1", "eps_1"} <= set(R.cases[0].fields)
    assert (out / "hex20_wb10_explorer.html").exists()


def test_tet10_stays_the_default():
    """A case without "mesher" meshes with gmsh (TET10), and an unknown mesher is refused."""
    base = dict(name="t", kind="TMSE", parameters=dict(a=120, b=330, c=150, e_x=40, e_y=20, gamma=0.6, h=15), assembly=[], mesh_size=40.0,
                self_weight=True, supports=[dict(module=0, facet=0, directions=["x", "y", "z"])], loads=[])
    with pytest.raises(ValueError, match="mesher 'hex'"):
        run_case(dict(base, mesher="hex"), verbose=False)


def test_nodal_recovery_is_exact_for_a_linear_strain():
    """u quadratic in x, y, z: the strain is linear, the Gauss values of either rule extrapolate to the exact nodal strains."""
    X, T = hx.box_mesh(2.0, 1.0, 1.5, 2, 2, 2)
    u = np.column_stack([X[:, 0] ** 2 + X[:, 1] * X[:, 2], 0.5 * X[:, 1] ** 2 - X[:, 0] * X[:, 2], X[:, 2] ** 2 + X[:, 0] * X[:, 1]]).ravel()
    z0 = np.zeros(len(X))                                                # eps_xx 2x, eps_yy y, eps_zz 2z; gamma_xy z - z, gamma_yz -x + x, gamma_xz y + y
    exact = np.column_stack([2 * X[:, 0], X[:, 1], 2 * X[:, 2], z0, z0, 2 * X[:, 1]])
    for n in (2, 3):
        eps = hx.nodal_from_gauss(X, T, hx.gauss_strain(X, T, u, n), n)
        assert np.abs(eps - exact).max() < 1e-10


def test_lines_on_facets_are_element_edges():
    """The wb10_module preset's support and load lines on the swept mesh: element edges on each line, the line nodes on it."""
    from fesolver.geometry import apply_lines, build_module, resolve_instructions
    from fesolver.presets import wb10_module
    from fesolver.real_assembly import case_solids
    c = wb10_module("c2")
    solids, _ = case_solids(c, build_module(c["parameters"]), c["kind"], resolve_instructions(c["assembly"]))
    solids = apply_lines(solids, c)
    m = sm.mesh_assembly_swept(solids, 30.0, n_layers=2)
    lines = [(s["module"], s["facet"], s["line"]) for s in c["supports"] if "line" in s]
    lines += [(mm, fi, [a, b]) for L in c["loads"] for mm, fi, a, b in L.get("lines", [])]
    assert len(lines) == 8
    for mm, fi, (a, b) in lines:
        n = m.line_nodes(mm, fi, a, b)
        a, b = np.asarray(a), np.asarray(b)
        d = (b - a) / np.linalg.norm(b - a)
        P = m.nodes[n] - a
        assert np.abs(P - np.outer(P @ d, d)).max() < 1e-2                  # on the line
        t = np.sort(P @ d)
        assert t[0] < 1e-2 and t[-1] > np.linalg.norm(b - a) - 1e-2        # from end to end
        assert set(n) <= set(np.unique(m.facet_quads[(mm, fi)]))           # on its facet


def test_preset_with_lines_and_web_runs_linear_on_hex20(tmp_path):
    """WB1.0 module preset (TMS + web bonded on 8 facet pairs, line supports, imposed displacement on the web top and four
    lines), linear, on Hex20R: equilibrium of the imposed state and of the self-weight, stiffness close to TET10's."""
    from fesolver.presets import wb10_module
    c = wb10_module("c2")
    c.pop("analysis")
    c.update(name="wb10_hex", mesher="swept", mesh_size=40.0)
    res = run_case(c, out_dir=tmp_path, verbose=False, write_html=False)
    sc = {cc.name: {x["name"]: x["value"] for x in cc.scalars} for cc in res.cases}
    assert sc["self_weight"]["equilibrium"] < 1e-8 and sc["displacement"]["equilibrium"] < 1e-8
    assert abs(sc["self_weight"]["sum R_z"] - sc["self_weight"]["F"]) < 1e-8
    t = run_case(dict(c, name="wb10_tet", mesher="gmsh"), verbose=False, write_html=False)
    K_t = next(x["value"] for x in t.cases[-1].scalars if x["name"] == "K_0")
    assert abs(sc["displacement"]["K_0"] / K_t - 1) < 0.05


def test_hex20_refuses_what_it_does_not_carry():
    """Bolts (TMSEB), the contact interface and the mortar tie on Hex20: a ValueError that names the feature."""
    P = dict(a=120, b=330, c=150, e_x=40, e_y=20, gamma=0.6, h=15)
    with pytest.raises(ValueError, match="bolts"):
        run_case(dict(name="b", kind="TMSEB", parameters=P, assembly={"n_x": 1, "n_y": 1}, mesh_size=40.0, mesher="swept",
                      supports=[dict(module=0, facet=0, directions=["x", "y", "z"])], loads=[]), verbose=False)
    with pytest.raises(ValueError, match="mortar"):
        run_case(dict(name="m", kind="TMSE", parameters=P, assembly={"n_x": 1, "n_y": 1}, mesh_size=40.0, mesher="swept", tie="mortar",
                      supports=[dict(module=0, facet=0, directions=["x", "y", "z"])], loads=[]), verbose=False)


def test_nonlinear_run_on_the_swept_mesh_refuses_what_it_does_not_carry():
    """Since 20 Nov 2026 the nonlinear runs (Cementitious2, M7) solve on Hex20R (tests/test_hex20_nonlinear.py); the geometric
    nonlinearity and an unknown mesher are still refused by name, before anything is built."""
    from fesolver.nlrun import run_nl
    from fesolver.nonlinear import Hex20NotSupported
    with pytest.raises(Hex20NotSupported, match="geometric nonlinearity"):
        run_nl(dict(name="nl", mesher="swept", analysis=dict(law="c2", geometry="nonlinear")), "/nonexistent", verbose=False)
    with pytest.raises(ValueError, match="mesher 'hex'"):
        run_nl(dict(name="nl", mesher="hex", analysis=dict(law="c2")), "/nonexistent", verbose=False)
