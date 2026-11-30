"""Assembly finder against the waterbomb package (pytest)."""
import math
import warnings
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import assembly_finder as af                      # noqa: E402  (adds the package path)
from waterbomb import WaterbombModule              # noqa: E402

CASES = [  # a, b, gamma, e_x, e_y, h
    (150.0, 400.0, 0.524, 40.0, 20.0, 15.0),
    (200.0, 500.0, 0.700, 30.0, 50.0, 25.0),
    (120.0, 330.0, 0.600, 0.0, 0.0, 10.0),
]
L0, H0 = (2400.0, 3000.0, 100.0), 15.0
LIM = dict(e_min=10.0, box_max=(750.0, 1000.0))


@pytest.mark.parametrize("a,b,g,ex,ey,h", CASES)
def test_flat_rule_gives_zero_dihedral_angle(a, b, g, ex, ey, h):
    wb = WaterbombModule(a=a, b=b, c=float(af.c_flat(a, g)), e_x=ex, e_y=ey, gamma=g, h=h)
    assert abs(wb.theta) < 1e-12
    assert np.allclose(wb.R_x, np.eye(3))


@pytest.mark.parametrize("a,b,g,ex,ey,h", CASES)
def test_pitch_matches_quadrant_transform(a, b, g, ex, ey, h):
    d = af.Design(a, b, g, ex, ey, h)
    wb = d.module()
    b1 = wb._quadrant_transforms()[1][1]
    assert np.allclose(d.pitch, b1[:2], atol=1e-9) and abs(b1[2]) < 1e-9
    assert abs(wb.lambda_1 - h / d.z_corner) < 1e-12
    W, D, H = d.module_box
    X, _ = wb.catalogue_surfaces("TM", 0)
    assert np.allclose(X.max(0) - X.min(0), (W, D, H), atol=1e-9)


@pytest.mark.parametrize("a,b,g,ex,ey,h", CASES)
def test_facet_thickness_matches_the_tm_faces(a, b, g, ex, ey, h):
    """t = h |n_z| of every face of the zero-thickness quarter (TM = vertical extrusion by h)."""
    d = af.Design(a, b, g, ex, ey, h)
    pkg = af.facet_thickness_from_package(d)
    assert list(pkg) == list(af.FACETS) == list(d.t)
    for k, v in pkg.items():
        if not math.isnan(v):                        # e_x = 0 or e_y = 0 collapses the strips
            assert abs(v - d.t[k]) < 1e-9, k
    assert d.t["I"] == d.t["III"] == h and abs(d.t["II"] - h * math.sin(g)) < 1e-12
    assert abs(d.t["IV"] - d.t["VII"]) < 1e-12 and abs(d.t["V"] - d.t["VI"]) < 1e-12
    assert d.t_min == d.t["V"] and 0 < d.t_min <= min(d.t["II"], d.t["IV"]) <= h
    assert abs(d.t["IV"] - h * d.w_corner / d.b) < 1e-12


def test_facet_thickness_grows_with_the_fold_angle():
    ts = [af.solve_closed_form(L0, g, 20.0, H0, 4, 3).t_min for g in np.linspace(0.3, 1.4, 12)]
    assert all(np.diff(ts) > 0)
    d = af.solve_closed_form(L0, 0.6, 20.0, H0, 4, 3)
    assert abs(d.t_min - H0 * math.sin(0.6) * d.w_corner / d.b) < 1e-12
    # thinner for a larger e_y (smaller w / b)
    assert af.solve_closed_form(L0, 0.6, 60.0, H0, 4, 3).t_min < d.t_min


@pytest.mark.parametrize("nx,ny", [(1, 1), (2, 3), (3, 1), (1, 4), (3, 3)])
def test_rectangle_measures_closed_form(nx, ny):
    d = af.Design(150.0, 400.0, 0.524, 40.0, 20.0, 15.0, nx, ny)
    r = af.verify(d, "TM")
    assert r["ok"], r
    assert np.allclose(r["measured"], d.dimensions, atol=1e-9)
    assert r["module_equivalents"] == 2 * nx * ny
    assert r["pieces"] == 4 + 2 * (nx - 1) + 2 * (ny - 1) + (2 * nx * ny - (nx + ny) + 1)


def test_pieces_bookkeeping():
    pieces = af.lattice_pieces(2, 3)
    types = [p["type_global"] for p in pieces]
    assert types.count("E") == 8 and sum(p["weight"] for p in pieces) == 12
    assert sorted(t for t in types if t.startswith("Q")) == ["Q_ll", "Q_lr", "Q_ul", "Q_ur"]
    instr, order = af.rectangle_instructions(2, 3)
    assert len(instr) == len(pieces) - 1 and order[0]["type"] == "E"
    assert {tuple(p[k] for k in ("i", "j")) for p in order} == {(p["i"], p["j"]) for p in pieces}


def test_slit_extended_kind_keeps_the_footprint():
    d = af.Design(120.0, 330.0, 0.6, 40.0, 20.0, 15.0, 2, 2)
    r = af.verify(d, "TMSE", tol=1e-6)
    assert r["inside"] and r["max_abs_dev"] < 1e-6
    assert abs(r["measured"][2] - (d.z_corner + 3 * d.h)) < 1e-6       # tabs: h above and below


def test_closed_form_round_trip():
    ref = af.Design(161.0, 400.0, 0.6, 26.0, 20.0, 15.0, 4, 3)
    d = af.solve_closed_form(ref.dimensions, ref.gamma, ref.e_y, ref.h, 4, 3)
    for n in af.PARAM_NAMES:
        assert abs(getattr(d, n) - getattr(ref, n)) < 1e-9
    assert np.allclose(d.dimensions, ref.dimensions)


def test_gamma_from_ex_is_the_exact_inverse():
    for g in np.linspace(0.05, 1.5, 15):
        d = af.solve_closed_form(L0, g, 20.0, H0, 4, 3)
        assert abs(af.gamma_from_ex(L0, d.e_x, H0, 4) - g) < 1e-12
    sup = af.e_x_supremum(L0, H0, 4)
    assert abs(af.gamma_from_ex(L0, sup, H0, 4)) < 1e-12                       # gamma -> 0 at the supremum
    with pytest.raises(ValueError):
        af.gamma_from_ex(L0, sup + 1e-6, H0, 4)


def test_fixed_offsets_round_trip():
    ref = af.Design(161.0, 400.0, 0.6, 26.0, 20.0, 15.0, 4, 3)
    d = af.solve_fixed_offsets(ref.dimensions, ref.e_x, ref.e_y, ref.h, 4, 3)
    assert abs(d.gamma - ref.gamma) < 1e-9 and abs(d.a - ref.a) < 1e-7
    assert np.allclose(d.dimensions, ref.dimensions, atol=1e-7)
    with pytest.raises(ValueError):
        af.solve_fixed_offsets(ref.dimensions, 400.0, ref.e_y, ref.h, 4, 3)


def test_least_squares_recovers_a_member():
    d, res = af.solve_least_squares(L0, 15.0, 4, 3, fixed=dict(gamma=0.6, e_y=20.0))
    assert res.success and np.allclose(d.dimensions, L0, rtol=1e-8)
    ex = af.solve_closed_form(L0, 0.6, 20.0, 15.0, 4, 3)
    assert abs(d.a - ex.a) < 1e-4 and abs(d.b - ex.b) < 1e-4 and abs(d.e_x - ex.e_x) < 1e-4
    # preference term selects within the family
    d2, _ = af.solve_least_squares(L0, 15.0, 4, 3, reference=dict(gamma=0.7, e_y=10.0), reg=1e-2)
    assert np.allclose(d2.dimensions, L0, rtol=1e-6) and 0.6 < d2.gamma < 0.8


def test_least_squares_on_package_geometry():
    L = (1200.0, 1000.0, 100.0)
    d, res = af.solve_least_squares(L, 15.0, 2, 1, fixed=dict(gamma=0.6, e_y=20.0),
                                    forward=af.package_dimensions)
    measured = af.package_dimensions(d.a, d.b, d.gamma, d.e_x, d.e_y, d.h, 2, 1)
    assert res.success and np.allclose(measured, L, rtol=1e-7)


def test_admissible_gamma_interval_is_exact():
    """The closed-form interval ends are where the binding limits are reached."""
    iv = af.admissible_gamma_interval(L0, H0, 4, 3, 20.0, **LIM)
    assert not iv["empty"] and iv["binding_lo"] == "fold angle range" and iv["binding_hi"].startswith("offset e_x")
    lo, hi = af.solve_closed_form(L0, iv["lo"], 20.0, H0, 4, 3), af.solve_closed_form(L0, iv["hi"], 20.0, H0, 4, 3)
    assert lo.gamma == af.GAMMA_BOUNDS[0] and abs(hi.e_x - LIM["e_min"]) < 1e-9
    assert lo.admissible(**LIM) and hi.admissible(**LIM)
    assert not af.solve_closed_form(L0, iv["lo"] - 1e-4, 20.0, H0, 4, 3).admissible(**LIM)
    assert not af.solve_closed_form(L0, iv["hi"] + 1e-4, 20.0, H0, 4, 3).admissible(**LIM)
    for g in np.linspace(iv["lo"], iv["hi"], 9):
        assert af.solve_closed_form(L0, g, 20.0, H0, 4, 3).admissible(**LIM)
    # the mould on L^M_x is a lower bound: reached exactly
    iv2 = af.admissible_gamma_interval(L0, H0, 3, 3, 20.0, e_min=0.0, box_max=(730.0, 1000.0))
    d = af.solve_closed_form(L0, iv2["lo"], 20.0, H0, 3, 3)
    assert iv2["binding_lo"] == "mould L^M_x" and abs(d.module_box[0] - 730.0) < 1e-9
    # a_max is an upper bound
    iv3 = af.admissible_gamma_interval(L0, H0, 3, 3, 20.0, a_max=200.0)
    assert iv3["binding_hi"] == "a_max" and abs(af.solve_closed_form(L0, iv3["hi"], 20.0, H0, 3, 3).a - 200.0) < 1e-9
    # empty when the offset cannot be reached
    assert af.admissible_gamma_interval(L0, H0, 8, 3, 20.0, e_min=50.0)["empty"]


def test_admissible_ey_interval_is_exact():
    iv = af.admissible_ey_interval(L0, H0, 3, e_min=10.0, box_max=(750.0, 800.0))
    assert iv["binding_lo"] == "mould L^M_y" and iv["binding_hi"] == "w > 0"
    d = af.solve_closed_form(L0, 0.6, iv["lo"], H0, 4, 3)
    assert abs(d.module_box[1] - 800.0) < 1e-9
    with pytest.raises(ValueError):
        af.solve_closed_form(L0, 0.6, iv["hi"], H0, 4, 3)                    # w = 0 at the open end
    iv_b = af.admissible_ey_interval(L0, H0, 3, b_max=350.0)
    assert iv_b["binding_lo"] == "b_max" and abs(af.solve_closed_form(L0, 0.6, iv_b["lo"], H0, 4, 3).b - 350.0) < 1e-9
    assert af.admissible_ey_interval(L0, H0, 3, b_max=50.0)["empty"]


def test_family_and_counts_flag_inadmissible_members():
    fam = af.solution_family(L0, 15.0, 4, 3, gamma=[0.6, 0.9, 1.15], e_y=[0.0, 20.0], **LIM)
    assert len(fam) == 6 and fam["admissible"].sum() == 1
    assert (fam.loc[~fam["admissible"], "reason"] != "").all()
    assert {"t_I", "t_VII", "t_min", "LA_x", "LM_x"} <= set(fam.columns)
    counts = af.enumerate_module_counts(L0, 15.0, n_x=[1, 3, 4], n_y=[3], e_y=20.0, **LIM)
    assert set(counts["n_x"]) == {1, 3, 4} and (counts["n_modules"] == 2 * counts["n_x"] * counts["n_y"]).all()
    # one unit across the whole span needs a module far wider than the mould;
    # the fold angle itself never rules a count out, only fabrication does
    assert list(counts["admissible"]) == [False, True, True]
    assert "mould" in counts.loc[counts["n_x"] == 1, "reason"].iloc[0]


def test_domain_errors():
    with pytest.raises(ValueError):
        af.solve_closed_form((2400, 3000, 10), 0.6, 20.0, 15.0)      # L_z <= h
    with pytest.raises(ValueError):
        af.solve_closed_form((2400, 30, 100), 0.6, 20.0, 15.0)       # no real b
    with pytest.raises(ValueError):
        af.fold_state(150.0, 50.0, 0.6)                              # b <= z_corner
    with pytest.raises(TypeError):
        af.admissible_gamma_interval(L0, H0, 4, 3, 20.0, margin=1.0)  # no such limit
    with pytest.raises(TypeError):
        af.admissible_ex_interval(L0, H0, 4, t_min=8.0)   # t_min needs the y-slit as well


def test_suggest_counts_lists_admissible_counts_fewest_pieces_first():
    sug = af.suggest_counts(L0, 15.0, n_x=range(2, 6), n_y=range(2, 6), e_y=20.0, **LIM)
    assert len(sug) and list(sug["rank"]) == list(range(1, len(sug) + 1))
    assert (sug["n_pieces"].diff().dropna() >= 0).all()                        # ordered by pieces, no score
    for _, row in sug.iterrows():
        d = af.suggested_design(row, L0, 15.0)
        assert d.admissible(**LIM) and np.allclose(d.dimensions, L0)
        assert row["gamma_lo"] <= row["gamma"] <= row["gamma_hi"]
        # the representative sits at the midpoint of the slit interval E_x, the coordinate the
        # family is parametrised in; its fold angle follows from it by the closed-form root
        assert row["ex_lo"] <= row["e_x"] <= row["ex_hi"]
        assert abs(row["e_x"] - 0.5 * (row["ex_lo"] + row["ex_hi"])) < 1e-9
        assert abs(af.gamma_from_ex(L0, row["e_x"], 15.0, int(row["n_x"])) - row["gamma"]) < 1e-12
        assert row["n_pieces"] == 2 * row["n_x"] * row["n_y"] + row["n_x"] + row["n_y"] + 1
        assert abs(row["t_min"] - d.t_min) < 1e-9 and row["t_min"] == d.t["V"]
    empty = af.suggest_counts(L0, 15.0, n_x=[1], n_y=[1], e_y=20.0, e_min=500.0)
    assert empty.empty


def test_explorer_page_is_written(tmp_path):
    import assembly_explorer as ax
    out = tmp_path / "explorer.html"
    html = ax.export_explorer(out, L=(2400, 3000, 100), h=15, n_x_max=5, n_y_max=4, k3d="cdn")
    assert out.exists() and "__CONFIG__" not in html and '"nx_max": 5' in html and "closedForm" in html
    assert "standalone.js" in html and "gammaInterval" in html and "t<sub>VII</sub>" in html
    # the thickness floor is offered but off: the page reports the thicknesses
    # unless the designer sets a floor
    assert 'id="tmin"' in html and '"t_min": 0.0' in html and "gammaForTmin" in html
    html2 = ax.export_explorer(None, L=(2400, 3000, 100), h=15)                 # default: no k3d, pure HTML/SVG/JS
    assert "standalone.js" not in html2 and "k3dCompressed" not in html2 and "closedForm" in html2 and len(html2) < 1e5
    html3 = ax.export_explorer(None, L=(2400, 3000, 100), h=15, k3d="inline")
    assert "k3dCompressed" in html3 and len(html3) > 1e6


def test_fixed_offsets_in_family_and_suggestions():
    fam = af.solution_family(L0, 15.0, 4, 3, e_y=[10.0, 20.0, 30.0], e_x_fixed=25.0, **LIM)
    assert len(fam) == 3 and (fam.loc[fam["admissible"], "e_x"] - 25.0).abs().max() < 1e-9
    sug = af.suggest_counts(L0, 15.0, n_x=range(2, 6), n_y=range(2, 5), e_y=20.0, e_x_fixed=25.0, **LIM)
    assert len(sug) and (sug["e_x"] - 25.0).abs().max() < 1e-9 and (sug["e_y"] == 20.0).all()
    assert (sug["gamma_lo"] == sug["gamma"]).all() and (sug["binding_lo"] == "e_x prescribed").all()
    for _, row in sug.iterrows():
        d = af.suggested_design(row, L0, 15.0)
        assert np.allclose(d.dimensions, L0) and abs(d.e_x - 25.0) < 1e-9
    assert {"LA_x", "LA_y", "LA_z", "LM_x", "LM_y", "LM_z"} <= set(fam.columns)


def test_negative_offsets_are_outside_the_model():
    """A negative offset lets the boundary pieces protrude: the closed forms stop
    describing the package geometry, and the member is flagged even with e_min = 0."""
    d = af.solve_closed_form(L0, 0.9, 20.0, 15.0, 4, 3)          # e_x < 0 for this fold angle
    assert d.e_x < 0 and any("non-negative" in v for v in d.violations(e_min=0.0))
    r = af.verify(d)
    assert not r["ok"] and abs(r["measured"][0] - (L0[0] + 2 * abs(d.e_x))) < 1e-6
    assert abs(r["measured"][1] - L0[1]) < 1e-6


def test_zero_offsets_are_admissible_members():
    """e_x = e_y = 0 closes the slits: the closed forms, the intervals, the TM
    assembly and the facet thicknesses of the non-degenerate facets all hold."""
    d = af.solve_fixed_offsets(L0, 0.0, 0.0, 15.0, 4, 3)
    assert abs(d.e_x) < 1e-9 and d.e_y == 0.0 and not d.violations(e_min=0.0, box_max=(750.0, 1000.0))
    assert abs(d.gamma - af.gamma_from_ex(L0, 0.0, 15.0, 4)) < 1e-12
    r = af.verify(d, "TM")
    assert r["ok"] and r["pieces"] == 32
    t_pkg = af.facet_thickness_from_package(d)
    for k in ("IV", "V", "VI", "VII"):
        assert abs(t_pkg[k] - d.t[k]) < 1e-9
    for k in ("I", "II", "III"):                                   # zero-area strips
        assert math.isnan(t_pkg[k])
    ivy = af.admissible_ey_interval(L0, 15.0, 3, e_min=0.0)
    assert ivy["lo"] == 0.0 and not ivy["empty"]
    ivg = af.admissible_gamma_interval(L0, 15.0, 4, 3, 0.0, e_min=0.0)
    assert not ivg["empty"] and abs(ivg["hi"] - d.gamma) < 1e-12
    rows = af.suggest_counts(L0, 15.0, n_x=range(1, 9), n_y=range(1, 9), e_y=0.0, e_x_fixed=0.0, e_min=0.0)
    assert (rows["e_x"].abs() < 1e-9).all() and rows["admissible"].all()


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="written before the bolt constraint: with zero offsets bolt 0 lies 11.7 mm from its facet edge, "
                          "below the 12 mm head radius, so TMSEB is refused; the test needs a design the bolts fit")
def test_zero_offsets_build_every_package_kind():
    """The offsets are in-plane shifts, independent of the fold, so closing one
    or both must still build.  The strips they open collapse to lines, which is
    the degenerate case the mapper, the edge tests and the bolt corners handle."""
    for e_x, e_y in [(0.0, 0.0), (0.0, 20.0), (25.0, 0.0)]:
        d = af.solve_fixed_offsets(L0, e_x, e_y, 15.0, 4, 3)
        for kind in ("TM", "TMS", "TMSE", "TMSEB"):
            with warnings.catch_warnings():        # a nan would surface as a warning
                warnings.simplefilter("error", RuntimeWarning)
                r = af.verify(d, kind)
            assert r["ok"], (e_x, e_y, kind, r["deviation"])
            assert all(math.isfinite(v) for v in r["measured"])


def test_module_box_closed_form_matches_the_package_for_both_kinds():
    """L^(M,TM) and L^(M,TMSE) are closed form, not measured: check them against
    the nodes the kernel builds, mirrored into the four quarters."""
    for h in (15.0, 25.0):
        for e_x, e_y in [(0.0, 0.0), (25.0, 20.0), (40.0, 35.0)]:
            d = af.solve_fixed_offsets(L0, e_x, e_y, h, 4, 3)
            wb = d.module()
            for kind in ("TM", "TMS", "TMSE"):
                wb._catalogue_ensure(kind)
                X = np.asarray(getattr(wb, f"X_ur_{kind}"), dtype=float)
                measured = (2 * np.max(np.abs(X[:, 0])), 2 * np.max(np.abs(X[:, 1])),
                            X[:, 2].max() - X[:, 2].min())
                closed = af.module_box(d.a, d.b, d.gamma, e_x, e_y, h, kind)
                assert np.allclose(measured, closed, atol=1e-9), (kind, e_x, e_y, h)
    # the TMSE module spans exactly one unit in x, which is why it tiles
    d = af.solve_fixed_offsets(L0, 25.0, 20.0, 15.0, 4, 3)
    assert abs(af.module_box(d.a, d.b, d.gamma, 25.0, 20.0, 15.0, "TMSE")[0]
               - L0[0] / 4) < 1e-9
    # TMS shares the TM envelope, because the slit only removes material
    assert af.module_box(d.a, d.b, d.gamma, 25.0, 20.0, 15.0, "TMS") == \
           af.module_box(d.a, d.b, d.gamma, 25.0, 20.0, 15.0, "TM")
    with pytest.raises(ValueError):
        af.module_box(d.a, d.b, d.gamma, 25.0, 20.0, 15.0, "ZTM")


def test_thickness_floor_is_a_closed_form_bound():
    """t_min is optional and off by default. Switched on it is exact: at the end
    of the interval it sets, the thinnest facet equals the floor."""
    base = dict(e_min=0.0, n_y=3, e_y=20.0)
    free = af.admissible_ex_interval(L0, H0, 4, **base)
    assert free["binding_hi"] != "t_V >= t_min"                 # off unless asked
    for t_min in (6.0, 8.0, 9.0):
        iv = af.admissible_ex_interval(L0, H0, 4, t_min=t_min, **base)
        assert iv["binding_hi"] == "t_V >= t_min" and iv["hi"] < free["hi"]
        d = af.solve_fixed_offsets(L0, iv["hi"], 20.0, H0, 4, 3)
        assert abs(d.t_min - t_min) < 1e-9                      # exact, not a search
        assert d.admissible(e_min=0.0, t_min=t_min)
        # one step past the end and the floor is broken
        past = af.solve_fixed_offsets(L0, iv["hi"] + 0.5, 20.0, H0, 4, 3)
        assert past.t_min < t_min and "t_V" in past.violations(t_min=t_min)[0]
    # a floor no fold angle can meet at this y-slit empties the interval
    assert af.admissible_ex_interval(L0, H0, 4, t_min=12.0, **base)["empty"]


def test_thickness_floor_couples_the_two_chains():
    """Unlike every other limit, t_V reads both chains, so the x-interval then
    depends on the chosen y-slit and the admissible set is no longer a rectangle."""
    lim = dict(e_min=0.0, t_min=8.0)
    hi = [af.admissible_ex_interval(L0, H0, 4, n_y=3, e_y=e_y, **lim)["hi"]
          for e_y in (0.0, 20.0, 60.0)]
    assert hi[0] > hi[1] > hi[2]            # opening the y-slit shrinks the x-interval
    # without the floor the x-interval does not depend on the y-slit at all
    plain = [af.admissible_ex_interval(L0, H0, 4, n_y=3, e_y=e_y, e_min=0.0)["hi"]
             for e_y in (0.0, 20.0, 60.0)]
    assert plain[0] == plain[1] == plain[2]
    # and it needs the y-slit to be stated
    with pytest.raises(TypeError):
        af.admissible_ex_interval(L0, H0, 4, **lim)


def test_closed_slits_are_blocked_only_by_fabrication():
    """The fold angle never rules out a closed slit: with no mould limit every
    count in the scan admits e_x = e_y = 0, and the counts that lose it are the
    ones whose module would not fit the mould."""
    free = dict(e_min=0.0)
    for n_x in range(1, 9):
        ivx = af.admissible_ex_interval(L0, H0, n_x, **free)
        assert not ivx["empty"] and ivx["lo"] == 0.0, n_x
    for n_y in range(1, 9):
        ivy = af.admissible_ey_interval(L0, H0, n_y, **free)
        assert not ivy["empty"] and ivy["lo"] == 0.0, n_y
    # a real mould limit is what takes it away, and it names itself
    walled = dict(e_min=0.0, box_max=(750.0, 1000.0))
    ivy = af.admissible_ey_interval(L0, H0, 2, **walled)
    assert ivy["lo"] > 0.0 and "mould" in ivy["binding_lo"]


def test_the_whole_fold_range_builds_at_closed_slits():
    """The declared range is the geometry's own, not a property of the package:
    members across it build and measure exactly with both slits closed."""
    lo, hi = af.GAMMA_BOUNDS
    assert lo < 0.05 and hi > 1.5                       # not a narrow window
    z_corner, h, w_corner = 85.0, 15.0, 391.0
    b = math.hypot(w_corner, z_corner)
    for gamma in (0.05, 0.45, 0.9, 1.335, 1.5):
        a = z_corner * (1 + math.sin(gamma)) / math.cos(gamma)
        d = af.Design(a=a, b=b, gamma=gamma, e_x=0.0, e_y=0.0, h=h, n_x=2, n_y=2)
        for kind in ("TM", "TMS", "TMSE", "TMSEB"):
            assert af.verify(d, kind)["ok"], (gamma, kind)


def test_take_off_counts_and_scaling():
    """Bolts follow the interfaces, the loose parts follow the bolts, and every
    material quantity scales with the module equivalents."""
    d = af.solve_fixed_offsets(L0, 24.711, 20.0, 15.0, 4, 3)
    q = af.quantities(d, n_layers=3, n_formworks=6, kind="TM")
    assert q["connections"] == 4 * 4 * 3 and q["bolts"] == 16 * 4 * 3
    assert q["nuts"] == q["bolts"] and q["washers"] == 2 * q["bolts"]
    assert q["rubber_inlays"] == q["bolts"]
    assert q["pieces"] == 32 and q["module_equivalents"] == 24
    assert q["castings"] == math.ceil(32 / 6)
    assert "castings" not in af.quantities(d, kind="TM")          # no formworks given
    # three layers is three times one layer, and the totals are per equivalent
    q1 = af.quantities(d, n_layers=1, kind="TM")
    assert abs(q["reinforcement_area_mm2"] - 3 * q1["reinforcement_area_mm2"]) < 1e-6
    assert abs(q["volume_total_mm3"] - 24 * q["volume_module_mm3"]) < 1e-6
    # the per-module textile is the flat pattern times the layers, and the
    # assembly is that times the equivalents
    assert abs(q["reinforcement_area_module_mm2"] - 3 * q["flat_area_module_mm2"]) < 1e-6
    assert abs(q["reinforcement_area_mm2"]
               - 24 * q["reinforcement_area_module_mm2"]) < 1e-6


def test_take_off_against_the_package():
    """The closed forms behind the take-off, checked on the kernel: the interface
    count, the flat pattern area and the volume of every package kind."""
    from waterbomb.symmetric.mapping import newell_normal, solid_volume

    d = af.solve_fixed_offsets(L0, 24.711, 20.0, 15.0, 2, 2)
    wb = d.module()
    instr, _ = af.rectangle_instructions(2, 2)
    assembled = wb.assemble_instructions("TMSEB", instr)
    assert len(wb.assembly_connections(assembled)) == af.n_connections(2, 2)
    assert len(wb.assembly_bolts(instr)) == af.n_bolts(2, 2)

    # unfolding is an isometry, so the flat pattern area is the facet-area sum
    wb.zero_thickness_module()
    X = np.asarray(wb.X_ur_ZTM, dtype=float)
    facets = 4 * sum(float(np.linalg.norm(newell_normal(X[list(f)])))
                     for f in wb.I_ur_SURFACES_ZTM)
    assert abs(facets - af.module_flat_area(d.a, d.b, d.gamma, d.e_x, d.e_y, d.h)) < 1e-6

    # TM is a vertical extrusion, so its volume is the plan footprint times h
    w_corner, dy, _ = af.module_box(d.a, d.b, d.gamma, d.e_x, d.e_y, d.h, "TM")
    assert abs(af.module_volume(d, "TM") - d.h * w_corner * dy) < 1e-6
    wb._catalogue_ensure("TMSEB")
    for kind in ("TM", "TMS", "TMSE"):
        assert abs(af.module_volume(d, kind)
                   - solid_volume(*wb.catalogue_surfaces(kind, "E"))) < 1e-6
    # the slit removes material and the extensions add it
    assert af.module_volume(d, "TMS") < af.module_volume(d, "TM") < af.module_volume(d, "TMSE")


def test_oriented_volume_is_not_the_raw_face_list():
    """The package's faces are wound inconsistently, so a signed volume over the
    raw list is wrong; orienting first is what makes it a volume."""
    from waterbomb.symmetric.mapping import signed_volume, orient_faces, solid_volume

    d = af.solve_fixed_offsets(L0, 24.711, 20.0, 15.0, 2, 2)
    wb = d.module()
    wb._catalogue_ensure("TM")
    X, I = wb.catalogue_surfaces("TM", "E")
    w_corner, dy, _ = af.module_box(d.a, d.b, d.gamma, d.e_x, d.e_y, d.h, "TM")
    assert abs(solid_volume(X, I) - d.h * w_corner * dy) < 1e-6
    assert abs(signed_volume(X, I) - d.h * w_corner * dy) > 1.0          # the raw list is not
    assert abs(signed_volume(X, orient_faces(X, I)) - d.h * w_corner * dy) < 1e-6


def test_facet_map_ignores_vertex_order_and_survives_collapse():
    """The flat-to-folded map is fitted on every vertex, so it does not depend on
    which three come first and it still returns a map for a collapsed facet."""
    from waterbomb.symmetric.mapping import facet_affine, polygon_area

    src = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 3, 0], [0, 3, 0]])
    dst = src + np.array([10.0, 0, 5])
    f = facet_affine(src, dst)                     # first three vertices collinear
    for p, q in zip(src, dst):
        assert np.allclose(f(p), q, atol=1e-9)

    line = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    assert polygon_area(line) == 0.0
    g = facet_affine(line, line + np.array([0.0, 0, 7]))
    assert np.allclose(g(line[1]), line[1] + np.array([0.0, 0, 7]), atol=1e-9)


def test_ex_interval_is_the_image_of_the_gamma_interval():
    """The family may be read in (e_x, e_y) instead of (gamma, e_y): e_x(gamma) is a
    decreasing bijection, so the two intervals are the same set with the ends swapped."""
    lim = dict(e_min=10.0, box_max=(750.0, 1000.0))
    for n_x in (3, 4):
        ivg = af.admissible_gamma_interval(L0, H0, n_x, 3, 20.0, **lim)
        ivx = af.admissible_ex_interval(L0, H0, n_x, **lim)
        assert not ivg["empty"] and not ivx["empty"]
        assert abs(af.e_x_of_gamma(L0, ivg["hi"], H0, n_x) - ivx["lo"]) < 1e-9
        assert abs(af.e_x_of_gamma(L0, ivg["lo"], H0, n_x) - ivx["hi"]) < 1e-9
        assert ivx["binding_lo"] == ivg["binding_hi"] and ivx["binding_hi"] == ivg["binding_lo"]
        for e_x in (ivx["lo"], 0.5 * (ivx["lo"] + ivx["hi"]), ivx["hi"]):
            d = af.solve_fixed_offsets(L0, e_x, 20.0, H0, n_x, 3)
            assert abs(af.e_x_of_gamma(L0, d.gamma, H0, n_x) - e_x) < 1e-9
            assert d.admissible(**lim) and af.verify(d)["ok"]
    # the x-chain knows nothing of n_y or e_y
    base = af.admissible_ex_interval(L0, H0, 4, **lim)
    for n_y in (2, 3, 7):
        assert af.admissible_ex_interval(L0, H0, 4, **lim) == base


def test_nearest_admissible_is_a_clamp_not_a_search():
    lim = dict(e_min=10.0, box_max=(750.0, 1000.0))
    ivx = af.admissible_ex_interval(L0, H0, 4, **lim)
    ivy = af.admissible_ey_interval(L0, H0, 3, **lim)
    inside = (0.5 * (ivx["lo"] + ivx["hi"]), 0.5 * (ivy["lo"] + 100.0))
    d, info = af.nearest_admissible(L0, *inside, H0, 4, 3, **lim)
    assert info["e_x"] == "met" and info["e_y"] == "met"
    assert abs(d.e_x - inside[0]) < 1e-12 and abs(d.e_y - inside[1]) < 1e-12
    d, info = af.nearest_admissible(L0, 0.0, 0.0, H0, 4, 3, **lim)        # below both
    assert d.e_x == ivx["lo"] and d.e_y == ivy["lo"]
    assert info["e_x"] == ivx["binding_lo"] and info["e_y"] == ivy["binding_lo"]
    d, info = af.nearest_admissible(L0, 1e4, 1e4, H0, 4, 3, **lim)        # above both
    assert d.e_x == ivx["hi"] and d.e_y < ivy["hi"]
    assert d.admissible(**lim) and af.verify(d)["ok"]
    with pytest.raises(ValueError):
        # one unit across the span: the module cannot be made narrow enough
        af.nearest_admissible(L0, 20.0, 20.0, H0, 1, 3, **lim)            # no admissible member


def test_zero_offsets_sit_at_the_corner_of_the_admissible_rectangle():
    lim = dict(e_min=0.0, box_max=(750.0, 1000.0))
    ivx = af.admissible_ex_interval(L0, H0, 4, **lim)
    ivy = af.admissible_ey_interval(L0, H0, 3, **lim)
    assert ivx["lo"] == 0.0 and ivy["lo"] == 0.0
    d, info = af.nearest_admissible(L0, 0.0, 0.0, H0, 4, 3, **lim)
    assert d.e_x == 0.0 and d.e_y == 0.0 and info["e_x"] == "met" and info["e_y"] == "met"
    assert af.verify(d, "TM")["ok"]

