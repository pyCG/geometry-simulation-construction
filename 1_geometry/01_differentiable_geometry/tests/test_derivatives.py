"""Exact parameter derivatives of the module geometry (waterbomb.dual, waterbomb.symmetric.derivatives) and the
analytic Jacobian of the Method 1 scan fit (scan.fit_jacobian), checked against central differences."""
import math

import numpy as np
import pytest

from waterbomb import dual as D
from waterbomb.symmetric import derivatives as dv
from waterbomb.symmetric import inputs
from waterbomb.symmetric import scan as sc

# design points away from the boundaries of the parameter box (WB_FASSADE has e_x = e_y = 0: one-sided only)
DESIGNS = ("WB_FIGURES", "DP-SERIES", "DP-UNIT")


def test_dual_elementary_functions_match_central_differences():
    x0, y0 = 0.37, -1.3
    funs = {
        "sin": (lambda x, y: np.sin(x) * y, None), "cos": (lambda x, y: np.cos(x) + y * y, None),
        "sqrt": (lambda x, y: np.sqrt(x * x + y * y), None), "arctan2": (lambda x, y: np.arctan2(y, x), None),
        "arccos": (lambda x, y: np.arccos(x) / y, None), "pow": (lambda x, y: (x + 2) ** 3 - y ** 2, None),
        "xm": (lambda x, y: D.xm.atan2(y, x) + D.xm.hypot(x, y) + D.xm.acos(x) * D.xm.tan(x), None),
        "div": (lambda x, y: (1.0 - x) / (y * x), None), "abs": (lambda x, y: abs(y) * x, None),
    }
    for name, (f, _) in funs.items():
        v = D.seed({"x": x0, "y": y0}, ("x", "y"))
        r = f(v["x"], v["y"])
        h = 1e-6
        fd = [(f(x0 + h, y0) - f(x0 - h, y0)) / (2 * h), (f(x0, y0 + h) - f(x0, y0 - h)) / (2 * h)]
        assert r.v == pytest.approx(f(x0, y0), abs=1e-14), name
        assert np.allclose(r.g, fd, rtol=1e-7, atol=1e-9), name


def test_float_build_is_untouched_by_the_dual_path():
    kw = inputs.module_inputs("DP-SERIES")
    wb = dv._build(kw, "TMSEB")
    for k in dv.STAGES:
        X = getattr(wb, f"X_ur_{k}")
        assert X.dtype == np.float64 or k == "ZTM" and X.dtype.kind in "fi", k


@pytest.mark.parametrize("name", DESIGNS)
@pytest.mark.parametrize("kind", dv.STAGES)
def test_node_derivatives_match_central_differences(name, kind):
    kw = inputs.module_inputs(name)
    X, dX, _ = dv.node_jacobian(kw, kind)
    fd = dv.central_difference(lambda k: getattr(dv._build(k, kind), f"X_ur_{kind}"), kw, rel=1e-6)
    assert dX.shape == X.shape + (7,)
    assert np.max(np.abs(dX - fd)) <= 1e-7 * max(1.0, np.max(np.abs(fd)))


@pytest.mark.parametrize("name", DESIGNS)
def test_catalogue_and_facet_plane_derivatives(name):
    kw = inputs.module_inputs(name)
    X, F, dX = dv.catalogue_jacobian(kw)
    fd = dv.central_difference(lambda k: dv._build(k, "TMSEB").catalogue_surfaces("TMSEB", 0)[0], kw)
    assert np.max(np.abs(dX - fd)) <= 1e-7 * np.max(np.abs(fd))
    planes = dv.facet_planes(X, dX, F)

    def plane_params(k):
        Xk, Fk = dv._build(k, "TMSEB").catalogue_surfaces("TMSEB", 0)
        z = np.zeros_like(Xk)[..., None].repeat(7, -1)
        return np.array([np.r_[n, d] for n, d, _, _ in dv.facet_planes(Xk, z, Fk)])

    fdp = dv.central_difference(plane_params, kw)
    an = np.array([np.r_[dn, dd[None, :]] for _, _, dn, dd in planes])
    assert np.max(np.abs(an - fdp)) <= 1e-6 * max(1.0, np.max(np.abs(fdp)))


def test_only_some_parameters_can_be_differentiated():
    kw = inputs.module_inputs("DP-SERIES")
    X, dX, _ = dv.node_jacobian(kw, "TMSEB", params=("h", "gamma"))
    X7, dX7, _ = dv.node_jacobian(kw, "TMSEB")
    assert np.array_equal(X, X7)
    assert np.allclose(dX, dX7[..., [6, 5]], rtol=1e-12, atol=1e-12)


def test_scan_fit_jacobian_on_the_catalogue_solid_is_exact():
    """Points scattered around the nominal solid: the analytic Jacobian equals central differences of small step,
    and a fit with it reaches the parameters of the forward-difference fit."""
    kw = inputs.module_inputs("DP-SERIES")
    mesh, *_ = sc.build_nominal_mesh(kw)
    rng = np.random.default_rng(1)
    pts = np.asarray(mesh.sample(4000, seed=1)) + rng.normal(0, 0.5, (4000, 3))
    fp = list(sc.PARAM_NAMES)
    x = np.array([kw[k] for k in fp], float) * (1 + 0.01 * rng.standard_normal(7))
    J = sc.fit_jacobian(x, pts, kw, fp)

    def dist(xx):
        k = dict(kw); k.update(zip(fp, xx))
        return sc.closest_on_surface(sc.build_nominal_mesh(k)[0], pts)[1]

    Jc = np.empty_like(J)
    for i, k in enumerate(fp):
        h = 1e-8 if k == "gamma" else 1e-5
        e = np.zeros(7); e[i] = h
        Jc[:, i] = (dist(x + e) - dist(x - e)) / (2 * h)
    assert np.max(np.linalg.norm(J - Jc, axis=0) / np.linalg.norm(Jc, axis=0)) < 1e-6

    shifted = dict(kw); shifted.update(zip(fp, x))
    a = sc.fit_parameters(pts, shifted, n_sub=1500, bounds_rel=0.1, jac="2-point")
    b = sc.fit_parameters(pts, shifted, n_sub=1500, bounds_rel=0.1, jac="analytic")
    assert b["jac"] == "analytic" and b["jac_rows"]["n_exact"] == 1500
    assert np.allclose(a["param_values"], b["param_values"], rtol=1e-6)
    assert np.allclose(a["param_std"], b["param_std"], rtol=1e-3)
    assert math.isclose(a["rms_after"], b["rms_after"], rel_tol=1e-6)


def test_slit_factor_argument_is_used():
    """thick_module_slits used 0.5 whatever factor it was given; the default keeps the former nodes."""
    kw = inputs.module_inputs("DP-SERIES")
    X05 = dv._build(kw, "TMS", slit_factor=0.5).X_ur_TMS
    X06 = dv._build(kw, "TMS", slit_factor=0.6).X_ur_TMS
    assert np.array_equal(X05[:24], X06[:24]) and not np.allclose(X05[24:], X06[24:])
