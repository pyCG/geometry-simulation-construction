"""
Constraints of the module and the valid ranges of its inputs.

A module is valid when every stage up to TMSEB builds and passes its checks:
the slit of TMS (TMS.check_slit, the four pairs of interface facets intersect
and every plane-edge intersection lies on its edge) and the bolts of TMSEB
(TMSEB.check_bolts, every bolt on one facet with its head clear of the facet
boundary, the edge distance e_b at its reference corner, no overlapping
heads).  The webs and the sandwich need the pocket as well (a - c sin gamma > 0,
c cos gamma > 0).  A failed check raises ValueError, so an invalid module is
never built.

valid_range holds every other input and returns the interval of one input
around its value over which the module stays valid: closed-form bounds first
(existence of the fold, w > 0, and the pocket), then an outward search from the
value with a bisection at the first failure.
"""
import contextlib
import io

import numpy as np

#: absolute search bounds of the inputs (gamma in rad)
SEARCH = {"a": (10.0, 1000.0), "b": (10.0, 1500.0), "c": (1.0, 1000.0), "gamma": (np.radians(0.5), np.radians(89.5)),
          "e_x": (0.0, 300.0), "e_y": (0.0, 300.0), "h": (1.0, 100.0), "e_b": (1.0, 200.0), "d1": (-100.0, 200.0),
          "d2": (-100.0, 200.0), "d_b": (2.0, 40.0)}


def build(params, pocket=True):
    """The module of the inputs with every stage up to TMSEB, or ValueError
    with the first failed check (pocket=True: the pocket of the webs too)."""
    from .module import WaterbombModule
    wb = WaterbombModule(**params)
    with contextlib.redirect_stdout(io.StringIO()):
        wb.compute.all()
    if pocket:
        wb._require_pocket()
    return wb


def is_valid(params, pocket=True, extra=None):
    """True when the module builds and passes its checks, and extra(wb) (a
    further check that raises, optional) passes as well."""
    try:
        wb = build(params, pocket)
        if extra is not None:
            extra(wb)
        return True
    except Exception:                                   # any failed stage makes the module invalid
        return False


def webs_fit(t_xz, t_yz):
    """A check for valid_range: upper webs of thickness t_xz and t_yz fit the
    pocket and stay clear of the TMSEB bolts (Eq. 14 of the notebook, the same
    limit as along the whole length of the webs in the designs of the package)."""
    def check(wb):
        if t_xz > 0 or t_yz > 0:
            wb._check_t("xz", t_xz)
            wb._check_t("yz", t_yz)
            if t_xz > wb.web_t_bolts("xz") + 1e-9 or t_yz > wb.web_t_bolts("yz") + 1e-9:
                raise ValueError("an upper web reaches a TMSEB bolt")
    return check


def _with(params, name, value, flat):
    p = dict(params)
    p[name] = float(value)
    if flat:
        p["c"] = p["a"] / (1.0 + np.sin(p["gamma"]))
    return p


def closed_form_bounds(params, name, flat=False):
    """Bounds of one input from the existence of the fold (the fold height
    z = a tan(pi/4 - gamma/2) below the panel length b) and from the pocket
    (c sin gamma < a), the others held."""
    lo, hi = SEARCH[name]
    a, b, c, g = params["a"], params["b"], params["c"], params["gamma"]
    if name == "b":
        lo = max(lo, a * np.tan(np.pi / 4 - g / 2))
    elif name == "a":
        hi = min(hi, b / np.tan(np.pi / 4 - g / 2))
        if not flat:
            lo = max(lo, c * np.sin(g))
    elif name == "gamma":
        lo = max(lo, np.pi / 2 - 2 * np.arctan(b / a))
        if not flat and c > a:
            hi = min(hi, np.arcsin(a / c))
    elif name == "c":
        hi = min(hi, a / np.sin(g))
    return lo, hi


def valid_range(params, name, flat=False, pocket=True, rel=2.5e-3, step=1 / 32, extra=None):
    """(lo, hi) of the input `name` around its value over which the module is
    valid (and passes extra), the other inputs held (c follows a/(1 + sin gamma)
    when flat)."""
    v0 = float(params[name])
    lo_cf, hi_cf = closed_form_bounds(params, name, flat)
    span = SEARCH[name][1] - SEARCH[name][0]
    ok = lambda v: is_valid(_with(params, name, v, flat), pocket, extra)
    out = []
    for sgn, bound in ((-1, lo_cf), (1, hi_cf)):
        good, s = v0, step * span
        bad = None
        while True:
            v = good + sgn * s
            if (sgn < 0 and v <= bound) or (sgn > 0 and v >= bound):
                v = bound - sgn * rel * span * 1e-3                 # just inside the closed-form bound
                if ok(v):
                    good = v
                    break
                bad = v
                break
            if ok(v):
                good, s = v, 2 * s
            else:
                bad = v
                break
        if bad is not None:                                          # bisection between good and bad
            for _ in range(40):
                if abs(bad - good) <= rel * span:
                    break
                m = 0.5 * (good + bad)
                good, bad = (m, bad) if ok(m) else (good, m)
        out.append(good)
    return out[0], out[1]


def valid_ranges(params, names, flat=False, pocket=True, **kw):
    """valid_range of every input in names: {name: (lo, hi)}."""
    return {n: valid_range(params, n, flat=flat, pocket=pocket, **kw) for n in names
            if not (flat and n == "c")}


def constraints_table(wb):
    """The checks of a built module as a markdown table: the slit (segments and
    the eight lambdas), the bolts (smallest clearance of a centre or an exit to
    the boundary of its facet, the edge distance at the reference corner, the
    smallest distance between two centres) and the pocket of the webs."""
    from .web_checks import md_table
    lam = wb.slit_lambdas()
    clear, corner = np.inf, np.inf
    for e in wb.bolt_entries:
        for key in ("c_outer", "c_outer_proj", "c_inner", "c_inner_proj"):
            clear = min(clear, wb.bolt_clearance(e[key])[1])
        q = e["c_outer"] - e["x_ref"]
        corner = min(corner, *(float(np.linalg.norm(q - (q @ v) * v)) for v in (e["v1"], e["v2"])))
    C = [e[k] for e in wb.bolt_entries for k in ("c_outer", "c_inner")]
    sep = min(float(np.linalg.norm(a - b)) for i, a in enumerate(C) for b in C[i + 1:])
    rows = [
        ("slit, pairs of interface facets that intersect", f"{len(wb.X_slit_points) // 2}", "4"),
        ("slit, plane-edge parameters $\\lambda$", f"[{lam.min():.3f}, {lam.max():.3f}]", "$0 \\le \\lambda \\le 1$"),
        ("bolts, clearance of a centre or exit to its facet boundary", f"{clear:.1f} mm",
         f"$\\ge d_{{\\mathrm{{head}}}}/2$ = {wb.d_head / 2:.1f} mm"),
        ("bolts, distance to the edges of the reference corner", f"{corner:.1f} mm", f"$\\ge e_b$ = {wb.e_b:.1f} mm"),
        ("bolts, smallest distance between two centres", f"{sep:.1f} mm", f"$\\ge d_{{\\mathrm{{head}}}}$ = {wb.d_head:.1f} mm"),
        ("pocket, $a - c\\sin\\gamma$", f"{wb.a - wb.c * wb.sg:.1f} mm", "$> 0$"),
    ]
    return md_table(("constraint", "value", "required"), rows)


def ranges_table(params, flat=False, names=("a", "b", "c", "gamma", "e_x", "e_y", "h", "e_b", "d1", "d2", "d_b"), **kw):
    """valid_range of every input as a markdown table, the others held."""
    from .web_checks import md_table
    rows = []
    for n, (lo, hi) in valid_ranges(params, names, flat=flat, **kw).items():
        f = np.degrees if n == "gamma" else float
        unit = "°" if n == "gamma" else "mm"
        span = SEARCH[n][1] - SEARCH[n][0]
        end = lambda v, k: f"{f(v):.2f}" + (" (end of the search)" if abs(v - SEARCH[n][k]) < 1e-2 * span and
                                            not (n in ("e_x", "e_y") and k == 0) else "")
        rows.append((n, f"{f(params[n]):.2f}", end(lo, 0), end(hi, 1), unit))
    return md_table(("input", "value", "lowest valid", "highest valid", "unit"), rows)
