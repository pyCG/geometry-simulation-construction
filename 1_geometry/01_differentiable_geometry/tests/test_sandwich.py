"""Sandwich of the module assembly (sandwich.py), flat and curved (pytest)."""
from collections import Counter

import numpy as np
import pytest

from waterbomb import WaterbombModule, module_inputs
from waterbomb.symmetric import sandwich as sw
from waterbomb.symmetric.mapping import newell_normal, orient_faces, signed_volume, solid_volume
from waterbomb.symmetric.web_checks import winding

#: crease line c as a multiple of the flat value a / (1 + sin gamma): flat, theta > 0, theta < 0
KINDS = {"flat": 1.0, "theta>0": 0.8, "theta<0": 1.6}


def module(kind="flat", **overrides):
    p = module_inputs(**overrides)
    p["c"] = KINDS[kind] * p["a"] / (1.0 + np.sin(p["gamma"]))
    wb = WaterbombModule(**p)
    wb.compute.all()
    return wb


@pytest.fixture(scope="module", params=list(KINDS))
def wb(request):
    return module(request.param)


def patch(wb):
    out = []
    for m in wb.assemble_instructions("TMSE", sw.PATCH):
        X = np.asarray(m["X"], float)
        F = orient_faces(X, m["I"])
        out.append((X, np.array([[f[0], f[k], f[k + 1]] for f in F for k in range(1, len(f) - 1)])))
    return out


def inside(X, F, n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    F = orient_faces(X, F)
    T = np.array([[f[0], f[k], f[k + 1]] for f in F for k in range(1, len(f) - 1)])
    lo, hi = X.min(axis=0), X.max(axis=0)
    Q = lo + rng.uniform(0.0, 1.0, (40 * n, 3)) * (hi - lo)
    return Q[np.abs(winding(Q, X, T)) > 0.5][:n]


def x_w_default(wb):
    free = wb.lower_web_free(wb.h)
    return 0.5 * sum(max(free, key=lambda ab: ab[1] - ab[0]))


def test_levels(wb):
    lv = wb.sandwich_levels()
    assert lv["z_lo"] == pytest.approx(-wb.h)
    assert lv["z_up"] == pytest.approx(wb.c * wb.cg + 2 * wb.h)
    X = wb.catalogue_surfaces("TMSE", 0)[0]
    assert X[:, 2].min() <= lv["z_lo"] + 1e-9 or abs(wb.theta) > 0     # flat: the tabs reach -h


def test_kinks_closed_form(wb):
    """Kink of a layer face z_0 with the row at +y: y_k = S_y - s_z cot(theta) - z_0 tan(theta/2)."""
    segs = wb.layer_segments("lower")
    if abs(wb.theta) < 1e-9:
        assert len(segs) == 1
        return
    b = wb._quadrant_transforms()[1][1]
    for which, z0 in (("lower", wb.sandwich_levels()["z_lo"]), ("upper", wb.sandwich_levels()["z_up"])):
        y_k = b[1] - b[2] / np.tan(wb.theta) - z0 * np.tan(wb.theta / 2)
        assert wb.layer_segments(which)[0][1] == pytest.approx(y_k, abs=1e-6)


def test_layers_clear_the_patch(wb):
    """No material of rows -1, 0, +1 crosses the layer faces; the tab ends come
    closest, at h (1 - cos(theta))."""
    worst = {"lower": np.inf, "upper": np.inf}
    for which in worst:
        segs = wb.layer_segments(which)
        y_lim = segs[1][1] if len(segs) > 2 else np.inf
        for X, _ in patch(wb):
            Xs = X[np.abs(X[:, 1]) <= y_lim]
            g = wb.layer_height(which, Xs[:, 1])
            c = (Xs[:, 2] - g) if which == "lower" else (g - Xs[:, 2])
            worst[which] = min(worst[which], c.min())
    for which, c in worst.items():
        assert c == pytest.approx(wb.h * (1 - np.cos(wb.theta)), abs=1e-6), which


def test_pads_ribs_lower_webs_are_free(wb):
    meshes = patch(wb)
    x_w = x_w_default(wb)
    for Xq, Fq in (wb.pad_quarter(), wb.rib_quarter(), wb.build_lower_web(x_w, wb.h)):
        X, F = wb.mirror_quarter(Xq, Fq, 0)
        P = inside(X, F)
        assert len(P) > 100
        for Xm, T in meshes:
            assert np.abs(winding(P, Xm, T)).max() < 0.5


def test_lower_web_closed_and_exact(wb):
    for x_w in [a + 0.5 * (b - a) for a, b in wb.lower_web_free(wb.h)]:
        X, F = wb.mirror_quarter(*wb.build_lower_web(x_w, wb.h), 0)
        edges = Counter(frozenset((f[k], f[(k + 1) % len(f)])) for f in orient_faces(X, F) for k in range(len(f)))
        assert set(edges.values()) == {2}
        assert solid_volume(X, F) == pytest.approx(wb.lower_web_volume(x_w, wb.h), rel=1e-10)
        used = X[sorted({i for f in F for i in f})]
        assert used[:, 2].min() >= wb.layer_height("lower", used[:, 1]).min() - 1e-9


@pytest.mark.parametrize("t", ["h", "bolt"])
def test_upper_web_reaches_the_upper_layer(wb, t):
    """Closed, exact (Eq. 20), top faces on the layer face over the whole plan of
    the webs, the part above the cap free of the patch; flat: V_up - V_web = h A."""
    t = wb.h if t == "h" else 0.99 * min(wb.web_t_bolts("xz"), wb.web_t_max("xz"))
    t_xz, t_yz = t, min(t, wb.web_t_max("yz"))
    X, F = wb.mirror_quarter(*wb.build_upper_web(t_xz, t_yz), 0)
    F = orient_faces(X, F)
    edges = Counter(frozenset((f[k], f[(k + 1) % len(f)])) for f in F for k in range(len(f)))
    assert set(edges.values()) == {2}
    V = wb.upper_web_volume(t_xz, t_yz)
    assert solid_volume(X, F) == pytest.approx(V, rel=1e-10)
    if signed_volume(X, F) < 0:
        F = [f[::-1] for f in F]
    a_top = 0.0
    for f in F:
        n = newell_normal(X[f])
        if n[2] > 0.5 * np.linalg.norm(n):
            assert np.abs(X[f][:, 2] - wb.layer_height("upper", X[f][:, 1])).max() < 1e-9
            a_top += n[2]
    A = wb.upper_web_plan_area(t_xz, t_yz)
    assert a_top == pytest.approx(A, rel=1e-10)
    V_pocket = wb.upper_web_volume_pocket(t_xz, t_yz)
    assert V > V_pocket                                           # the webs run on beyond the pocket
    if abs(wb.theta) < 1e-12:
        A_pocket = wb.upper_web_plan_area(t_xz, t_yz, pocket=True)
        assert V_pocket - wb.web_volume(t_xz, t_yz) == pytest.approx(wb.h * A_pocket, rel=1e-10)
    assert np.abs(X[:, 1]).max() > wb.y_folded + wb.e_y + 1.0     # beyond the edge U-H, to the end of the module
    P = inside(X, F)
    P = P[P[:, 2] > wb.web_cap(P[:, 1]) + 1e-6]
    assert len(P) > 50
    for Xm, T in patch(wb):
        assert np.abs(winding(P, Xm, T)).max() < 0.5


def test_lower_webs_run_to_the_end_and_miss_the_bolts(wb):
    """At every free position the lower webs reach the end of the plan of
    module O along their plane, and no TMSEB bolt of the patch reaches into them."""
    import contextlib
    import io
    from waterbomb.symmetric.web_envelope import covered_by_module
    patch_mods = wb.assemble_instructions("TMSE", sw.PATCH)
    with contextlib.redirect_stdout(io.StringIO()):
        bolts = wb.assembly_bolts(assembled=patch_mods, n_seg=24)
    ys = np.linspace(0.0, wb.module_ends()[1], 4001)
    for a, b in wb.lower_web_free(wb.h):
        x_w = 0.5 * (a + b)
        X, F = wb.mirror_quarter(*wb.build_lower_web(x_w, wb.h), 0)
        Q = np.c_[np.full_like(ys, x_w), ys]
        y_end = ys[covered_by_module(wb, "lower", Q)].max()           # end of module O on the line x = x_w
        assert X[:, 1].max() >= y_end - 1e-6
        T = np.array([[f[0], f[k], f[k + 1]] for f in orient_faces(X, F) for k in range(1, len(f) - 1)])
        for bo in bolts:
            assert np.abs(winding(np.asarray(bo["X"], float), X, T)).max() < 0.5


def test_free_positions_avoid_every_obstacle(wb):
    t = wb.h
    obstacles = wb.lower_pocket_heads()
    assert any(name.startswith("TMSEB") for name, _, _ in obstacles)
    for a, b in wb.lower_web_free(t):
        for x_w in np.linspace(a, b, 7):
            for _, lo, hi in obstacles:
                assert x_w + t / 2 <= lo + 1e-9 or x_w - t / 2 >= hi - 1e-9


def test_bolt_grips_and_seats(wb):
    t = wb.h
    free = wb.sandwich_bolts(t, t)
    assert {b["seat"] for b in free} == {"nut on facet I", "nut under facet III"}
    for b in free:
        assert b["grip"] == pytest.approx(t + 2 * wb.h)       # layer + pad or rib + plate
    thick = 2 * wb.d_head                                       # webs wider than the washer cover it
    lower = [b for b in wb.sandwich_bolts(t, t, t_xz=thick, t_yz=thick) if b["layer"] == "lower"]
    assert {b["seat"] for b in lower} == {"through the upper web, nut on the upper layer"}
    for b in lower:                                             # clamps both layers
        assert b["z_head"] == pytest.approx(-wb.h - t)
        assert b["z_nut"] == pytest.approx(wb.layer_height("upper", b["y"]) + t)
    x_b = wb.default_sandwich_bolts()["upper"][0][0]
    seats = [b["seat"] for b in wb.sandwich_bolts(t, t, x_w=x_b, t_lw=thick) if b["layer"] == "upper"]
    assert "through the lower web, nut under the lower layer" in seats


@pytest.mark.parametrize("kind", ["flat", "theta<0"])
def test_assembly_layers(kind):
    wb = module(kind)
    mods = wb.assemble_instructions("TMSE", sw.PATCH)
    pts = np.vstack([np.asarray(m["X"], float) for m in mods])
    for which in ("lower", "upper"):
        S = sw.layer_section(wb, mods, which, wb.h)
        X, F = sw.layer_solid(wb, mods, which, wb.h)
        assert solid_volume(X, F) > 0
        from matplotlib.path import Path as MPath
        assert not MPath(S).contains_points(pts[:, 1:], radius=-1e-3).any() or \
            not MPath(S[::-1]).contains_points(pts[:, 1:], radius=-1e-3).any()
    if kind == "flat":
        S = sw.layer_section(wb, mods, "lower", wb.h)
        assert np.allclose(S[:, 1], [-wb.h, -wb.h, -2 * wb.h, -2 * wb.h])


@pytest.mark.parametrize("n_x, n_y", [(1, 1), (2, 3), (4, 3), (3, 5)])
def test_rectangle_of_units(n_x, n_y):
    """rectangle_instructions: one piece per lattice site with i + j even, every
    piece placed once from module 0; the flat assembly covers 2 n_x S_x by
    2 n_y S_y in plan."""
    from waterbomb.symmetric.assembly_instructions import rectangle_instructions
    from waterbomb.symmetric.sandwich_checks import design_assembly
    ins, order = rectangle_instructions(n_x, n_y)
    sites = (2 * n_x + 1) * (2 * n_y + 1)
    assert len(order) == (sites + 1) // 2 and len(ins) == len(order) - 1
    assert sorted(r[1] for r in ins) == list(range(1, len(order)))
    wb = module("flat")
    mods = design_assembly(wb, n_x, n_y)
    assert len(mods) == len(order)
    S_x, S_y = wb._quadrant_transforms()[1][1][:2]
    X = np.vstack([np.asarray(m["X"], float) for m in mods])
    assert np.ptp(X[:, 0]) == pytest.approx(2 * n_x * S_x, rel=1e-9)
    assert np.ptp(X[:, 1]) == pytest.approx(2 * n_y * S_y, rel=1e-9)


def test_layer_bolt_layout(wb):
    """set_layer_bolts: positions on the quarter, the upper bolts on the centre
    line of the rib, the size rule of the TMSEB bolts, washers that leave the
    central zone or the strip are conflicts."""
    x_V, S_x = wb.e_x + wb.c * wb.sg, wb.strip_end()
    try:
        wb.set_layer_bolts(lower=(5.0, 4.0), n_upper=3, d_b=8.0)
        assert wb.layer_bolt_size() == pytest.approx((8.0, 16.0, 4.8))
        b = wb.default_sandwich_bolts()
        assert b["lower"] == [(5.0, 4.0)]
        assert [x for x, _ in b["upper"]] == pytest.approx([x_V + k * (S_x - x_V) / 4 for k in (1, 2, 3)])
        assert all(y == 0.0 for _, y in b["upper"])
        seats = {bo["seat"] for bo in wb.sandwich_bolts(wb.h, wb.h)}
        assert seats == {"nut on facet I", "nut under facet III"}
        wb.set_layer_bolts(lower=(wb.e_x, 0.0), n_upper=1, d_b=wb.e_y + 1.0)        # head 2 d_b wider than the strip
        seats = [bo["seat"] for bo in wb.sandwich_bolts(wb.h, wb.h)]
        assert seats == ["conflict, the washer leaves the central zone", "conflict, the washer leaves the strip"]
        wb.set_layer_bolts(lower=None, n_upper=0)
        assert wb.sandwich_bolts(wb.h, wb.h) == []
    finally:
        wb.set_layer_bolts()
