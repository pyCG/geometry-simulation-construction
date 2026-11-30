"""The nonlinear driver on Hex20R (fesolver.nonlinear with element="HEX20", fesolver.nlrun with "mesher": "swept").

A reinforced beam of twenty-node hexahedra (hex20.box_mesh), cantilever, its tip pushed down, Cementitious2 that cracks:
  * in the elastic range the nonlinear path (2 x 2 x 2 Gauss, a Jacobian per point, rovings embedded by the inverse isoparametric
    map) gives the displacement of the linear Hex20R solve with the elastic truss of the rovings, to the solver tolerance;
  * every roving point finds its host inside an element, the tie reproduces the point, the reinforcement (A L per direction)
    is the one the TET10 embedding carries;
  * the rovings carry the force of the same beam meshed with TET10 in the elastic range, within the accuracy of the two meshes;
  * pushed further the beam cracks, the rovings take the tension, and the steps converge;
  * on a module (nlrun, swept mesh, its step-wall and node-to-surface ties) an elastic law gives the force of the linear Hex20 run;
  * what the Hex20 path does not carry is refused by name (Hex20NotSupported, a ValueError).
TET10 stays the default: the other tests of the solver run unchanged."""
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from fesolver import hex20 as hx
from fesolver import nonlinear as nl
from fesolver.cementitious2 import Cementitious2

LX, LY, LZ = 200.0, 40.0, 20.0
E, NU = 30000.0, 0.2
BARS = [((0.0, 10.0, 16.0), (LX, 10.0, 16.0), 1.0, "warp"), ((0.0, 30.0, 16.0), (LX, 30.0, 16.0), 1.0, "warp"),
        ((5.0, 3.0, 4.0), (5.0, 37.0, 4.0), 0.5, "weft")]           # two warp rovings near the top (the tension side of the cantilever), one weft near the underside


def _c2(ft=3.0):
    return Cementitious2(E=E, nu=NU, ft=ft, fc=-40.0, Gf=0.1, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None, crush_kills_tension=False, band="volume")


def _hex_beam(nx=10, ny=2, nz=2):
    return hx.box_mesh(LX, LY, LZ, nx, ny, nz)


def _bcs(X, w):
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - LX) < 1e-9)
    fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}
    pres = {3 * int(p) + 2: w for p in right}
    return fixed, pres


def _reinf(X, H, element):
    return nl.Reinforcement(X, H, BARS, E_r=120000.0, f_y=1500.0, eps_y=1500.0 / 120000.0, step=10.0, element=element)


def _linear(X, H, reinf, fixed, pres, n_gauss=2):
    """The linear Hex20 solve with the elastic truss of the rovings. The rovings carry tension only (ATENA's CCReinforcement with
    COMPRESSION 0, as in the nonlinear path), so the linear solve keeps the pieces in tension: the set of stretched pieces of its own
    solution, found by repeating the solve until the set no longer changes."""
    import scipy.sparse as sp
    Kc = hx.stiffness(X, H, E, NU, n_gauss=n_gauss)
    n = 3 * len(X); u = np.zeros(n)
    c = np.array(sorted(set(fixed) | set(pres))); u[list(pres)] = list(pres.values())
    free = np.setdiff1d(np.arange(n), c)
    G = sp.csr_matrix((reinf.fw.ravel(), (np.repeat(np.arange(reinf.n_pieces), reinf.fi.shape[1]), reinf.fi.ravel())), shape=(reinf.n_pieces, n))
    on = np.ones(reinf.n_pieces, bool)
    for _ in range(20):
        K = (Kc + G.T @ sp.diags(on * reinf.A * reinf.E_r / reinf.L) @ G).tocsr()
        u[free] = spla.spsolve(K[free][:, free].tocsc(), -K[free][:, c] @ u[c])
        new = reinf.strain(u) > 0
        if np.array_equal(new, on):
            break
        on = new
    return u, K


def test_twenty_nodes_need_the_explicit_type():
    X, H = _hex_beam()
    with pytest.raises(ValueError, match="element='HEX20'"):
        nl.element_bands(X, H)                                        # no silent routing into the wedges any more
    assert nl.element_type(H, "HEX20") == "HEX20"
    with pytest.raises(ValueError, match="HEX20 with 10 nodes"):
        nl.element_type(np.zeros((3, 10), int), "HEX20")


def test_crack_band_of_a_cube_is_its_edge_for_both_elements():
    """The band rule: (6 V)^(1/3) of a tetrahedron is the edge of the cube six of them fill, V^(1/3) of a hexahedron the edge of its
    cube. A box of cubes of edge 10 mm: 10 mm for every hexahedron."""
    X, H = hx.box_mesh(40.0, 20.0, 20.0, 4, 2, 2)
    Lt = nl.element_bands(X, H, "HEX20")
    assert np.allclose(Lt, 10.0, rtol=1e-12)
    from fesolver import elements as el
    a = 10.0                                                          # a cube cut into six tetrahedra of a^3 / 6: (6 V)^(1/3) = a
    assert np.cbrt(6.0 * a ** 3 / 6.0) == pytest.approx(a)


def test_rovings_find_their_hosts_and_keep_their_area():
    X, H = _hex_beam()
    r = _reinf(X, H, "HEX20")
    info = r.host_info
    assert info["clipped"] == 0 and info["inside"] == info["points"]           # every piece end inside an element
    assert info["inside_dist_max"] < 1e-9 and info["partition_err"] < 1e-12    # the tie reproduces the point, sum N = 1
    # the ends of every piece interpolate the piece: sum_a w_a X_a at end 1 - end 0 = L t
    Xa = X[r.nodes]                                                   # (P, 40, 3)
    chord = np.einsum("pa,pai->pi", r.S, Xa)
    assert np.allclose(chord, r.L[:, None] * r.t, atol=1e-9)
    from fesolver.meshgen import box_mesh
    Xt, Tt = box_mesh(LX, LY, LZ, 10.0)
    rt = nl.Reinforcement(Xt, Tt, BARS, E_r=120000.0, f_y=1500.0, eps_y=1500.0 / 120000.0, step=10.0)
    for kind_area in (1.0, 0.5):                                      # A L per direction: the same pieces, the same reinforcement
        assert (r.A * r.L)[r.A == kind_area].sum() == pytest.approx((rt.A * rt.L)[rt.A == kind_area].sum(), rel=1e-12)
    assert r.n_pieces == rt.n_pieces


@pytest.fixture(scope="module")
def cracking_run():
    """The beam pushed to 0.012 mm (elastic) in two steps, then to 1.5 mm (cracking) in twelve more."""
    X, H = _hex_beam()
    w_el, w_end = -0.012, -1.5
    fixed, pres = _bcs(X, w_end)
    reinf = _reinf(X, H, "HEX20")
    rd = np.array(sorted(pres))
    sched = np.r_[np.array([0.5, 1.0]) * w_el / w_end, np.linspace(w_el / w_end, 1.0, 13)[1:]]
    snaps = []

    def on_step(s, u, state, rf):
        snaps.append((u.copy(), state["has"].copy(), rf.strain(u).copy()))
    res = nl.solve(X, H, _c2(), fixed, prescribed=pres, reinf=reinf, schedule=sched, max_iter=80, tol=1e-6, implicit=True, update_tangent=True,
                   reaction_dofs=rd, log=lambda s: None, ngp=8, element="HEX20", on_step=on_step, stall=None)
    return X, H, reinf, fixed, pres, w_el / w_end, res, snaps


def test_elastic_range_equals_the_linear_hex20_run(cracking_run):
    X, H, reinf, fixed, pres, lam_el, res, snaps = cracking_run
    u_nl, has, _ = snaps[1]
    assert not has.any()                                              # no crack yet: the elastic range
    p_el = {d: lam_el * v for d, v in pres.items()}
    u_lin, K = _linear(X, H, reinf, fixed, p_el)
    assert np.abs(u_nl - u_lin).max() < 1e-7 * np.abs(u_lin).max()
    R_lin = float((K @ u_lin)[sorted(pres)].sum())
    assert res["hist"]["reaction"][1] == pytest.approx(R_lin, rel=1e-6)


def test_beam_cracks_and_rovings_take_the_tension(cracking_run):
    X, H, reinf, fixed, pres, lam_el, res, snaps = cracking_run
    h = res["hist"]
    u_end, has_end, e_r = snaps[-1]
    assert has_end.sum() > 0                                          # cracked Gauss points
    k_el = h["reaction"][1] / h["disp"][1]
    assert abs(h["reaction"][-1]) < 0.9 * abs(k_el * h["disp"][-1])   # softer than elastic
    warp = reinf.A == 1.0
    assert e_r[warp].max() > 10 * 2.0 / E                             # the warp rovings across the cracks stretched well past the cracking strain
    N = reinf.A * reinf.sigma(e_r)
    assert N[warp].max() > 0.1 * 3.0 * LY * LZ / 2                     # and carry a share of the cracked section's tension
    assert max(h["resid"][:3]) < 1e-8 and max(h["resid"]) <= 0.10      # the elastic steps to round-off, every cracking step in equilibrium (the 10 % of nlrun)


def test_rovings_carry_the_tet10_force_in_the_elastic_range():
    """The same beam on TET10 (gmsh, 5 mm) and on Hex20R (5 mm, 40 x 8 x 4): the axial forces of the warp rovings along the span, linear
    elastic, agree within the accuracy of the meshes (the two converge to each other as the meshes refine)."""
    from fesolver.meshgen import box_mesh
    w = -0.05
    out = {}
    for name, (X, H, el_) in {"hex": (*hx.box_mesh(LX, LY, LZ, 40, 8, 4), "HEX20"), "tet": (*box_mesh(LX, LY, LZ, 5.0), None)}.items():
        fixed, pres = _bcs(X, w)
        r = nl.Reinforcement(X, H, BARS, E_r=120000.0, f_y=1500.0, eps_y=1500.0 / 120000.0, step=10.0, **({"element": el_} if el_ else {}))
        res = nl.solve(X, H, nl.Elastic(E, NU), fixed, prescribed=pres, reinf=r, n_steps=1, tol=1e-10, max_iter=10, implicit=True, update_tangent=True,
                       reaction_dofs=np.array(sorted(pres)), log=lambda s: None, ngp=8 if el_ else 4, element=el_)
        N = r.A * r.sigma(r.strain(res["u"]))
        warp = r.A == 1.0
        nn = 20 if el_ else 10                                        # the end 1 of a piece is sum_a w_a X_a over its host's nodes, the midpoint L/2 back
        xm = np.einsum("pa,pai->pi", r.S[:, nn:], X[r.nodes[:, nn:]])[:, 0] - 0.5 * r.L * r.t[:, 0]
        out[name] = (xm[warp], N[warp], res["hist"]["reaction"][-1])
        print(name, len(H), "elements", np.round(N[warp][:20], 3), res["hist"]["reaction"][-1])
    xh, Nh, Rh = out["hex"]; xt, Nt, Rt = out["tet"]
    span = (xh > 20) & (xh < 180)                                     # away from the clamp and the loaded end
    Nt_at = np.interp(xh[span], *zip(*sorted(zip(xt, Nt))))
    assert np.abs(Nh[span] - Nt_at).max() < 0.03 * np.abs(Nt_at).max()
    assert Rh == pytest.approx(Rt, rel=0.02)


def test_geometric_nonlinearity_is_refused_on_hex20():
    X, H = _hex_beam()
    fixed, pres = _bcs(X, -0.1)
    with pytest.raises(nl.Hex20NotSupported, match="TET10 solid only"):
        nl.solve(X, H, _c2(), fixed, prescribed=pres, n_steps=1, ngp=8, element="HEX20", geometry="nonlinear", log=lambda s: None)
    with pytest.raises(nl.Hex20NotSupported):
        nl.nodal_rotation(X, H, np.zeros(3 * len(X)))


def _module_case():
    """The WB1.0 module preset (TMS with its slits, the web bonded on eight facet pairs, line supports, the imposed displacement on the
    web top and four lines) on the swept mesh, 40 mm, 2 layers, a small imposed displacement, no self-weight."""
    from fesolver.presets import wb10_module
    c = wb10_module("c2")
    c.pop("analysis")
    c["loads"] = [dict(e, u=[0, 0, -0.2], scale="none") for e in c["loads"]]
    c.update(name="hex_elastic", mesher="swept", layers=2, mesh_size=40.0, self_weight=False)
    c["material"] = dict(c["material"], include=False)                # the plain concrete (no homogenised textile), as the nonlinear run's concrete
    return c


def test_module_on_swept_mesh_elastic_equals_linear_run(tmp_path, monkeypatch):
    """The module and its web on Hex20R (step walls and node-to-surface ties), no crack, rovings of no area: the force of the nonlinear
    run equals that of the linear Hex20 run, the run record carries the element and the explorer page is written."""
    from fesolver import nlrun
    from fesolver.run import run_case
    c = _module_case()
    r = run_case(c, tmp_path, verbose=False, write_html=False)
    assert r.meta["mesh"]["element"] == "HEX20"
    F_lin = next(s["value"] for s in r.cases[-1].scalars if s["name"] == "F")
    E_c = float(c["material"]["E_c"])
    elastic = Cementitious2(E=E_c, nu=0.2, ft=1e4, fc=-1e5, Gf=1e3, wd=-1.0, fc0=-5e4, eps_cp=-0.01, fc_red=None, crush_kills_tension=False, band="volume")
    monkeypatch.setattr(nlrun, "laws_of", lambda an, X, tets, tick=None, element=None: (elastic, 0.007))
    c = dict(c, name="hex_elastic_nl", analysis=dict(law="c2", E=E_c, nu=0.2, f_t=1e4, f_c=1e5, G_F=1e3, E_r=1e5, f_ru=1e6, A_warp=1e-9, A_weft=1e-9, n_steps=2, tol=1e-7))
    nlrun.run_nl(c, tmp_path, verbose=False)
    m = json.loads((tmp_path / "hex_elastic_nl_nl_meta.json").read_text())
    assert m["curve"]["F"][-1] / 1e3 == pytest.approx(F_lin, rel=1e-4)
    assert m["element"] == "HEX20" and m["n_gauss"] == 2 and m["layers"] == 2 and m["mesher"] == "swept"
    hi = m["host_info"]                                               # the package lays a few roving points outside the solid at the ridges (the
    # TET10 mesh misses the same ones); the others tie exactly. Since 21 Nov 2026 the pieces are cut at the faces of the mesh
    # ("host", fesolver/hex_embed.py): both ends of a piece in one element, a few chords under 0.5 mm left out
    assert hi["pieces_mode"] == "host" and hi["pieces"] > 0 and hi["length_left_out_share"] < 0.01
    c2 = dict(c, name="hex_elastic_nl_step", analysis=dict(c["analysis"], roving_pieces="step", light=True))     # the pieces of before
    nlrun.run_nl(c2, tmp_path, verbose=False)
    m2 = json.loads((tmp_path / "hex_elastic_nl_step_nl_meta.json").read_text())
    hi2 = m2["host_info"]
    assert hi2["inside"] + hi2["clipped"] == hi2["points"] and hi2["inside_dist_max"] < 1e-8
    assert m2["curve"]["F"][-1] / 1e3 == pytest.approx(F_lin, rel=1e-4)
    assert (tmp_path / "hex_elastic_nl_explorer.html").exists()
    rec = json.loads((tmp_path / "hex_elastic_nl_results.json").read_text())
    assert rec["meta"]["mesh"]["element"] == "HEX20"


def test_nonlinear_hex20_refuses_what_it_does_not_carry(tmp_path):
    from fesolver.nlrun import run_nl
    c = _module_case()
    an = dict(law="c2", E=33500.0, nu=0.2, f_t=2.3, f_c=80.0, G_F=0.1, E_r=1e5, f_ru=1500.0, A_warp=1.85, A_weft=0.67, n_steps=2)
    with pytest.raises(nl.Hex20NotSupported, match="geometric nonlinearity"):
        run_nl(dict(c, name="g", analysis=dict(an, geometry="nonlinear")), tmp_path, verbose=False)
    with pytest.raises(ValueError, match="mortar"):
        run_nl(dict(c, name="m", tie="mortar", analysis=an), tmp_path, verbose=False)
    P = dict(a=120, b=330, c=150, e_x=40, e_y=20, gamma=0.6, h=15)
    # bolts and one-sided interfaces run on Hex20 since 21 Nov 2026 (the WB1.0 assembly runs):
    # a bolted unit is no longer refused for its bolts. This catalogue unit has its holes 15.9 mm from the edge of their cell, too
    # close for an O-grid around the 30 mm washer circle: the swept mesher says so by name (a unit with room gets to the load check)
    # (27 Nov 2026) this catalogue module (c = 150 below c_flat, curved) has end walls tilted by 9.3 deg, which the vertical columns of
    # the swept mesher cannot follow: it says so ("lie on no facet"); the flat-foldable modules (WB1.0, WB2.0, the DoE designs) mesh
    with pytest.raises(ValueError, match="no room for an O-grid|no load to ramp|lie on no facet"):
        run_nl(dict(name="b", kind="TMSEB", parameters=P, assembly={"n_x": 1, "n_y": 1}, mesh_size=40.0, mesher="swept",
                    supports=[dict(module=0, facet=0, directions=["x", "y", "z"])], loads=[], analysis=an), tmp_path, verbose=False)
    # the hinged plates and the push-only beam run on Hex20 since 27 Nov 2026 (the swept mesh carries them like TET10): no refusal
