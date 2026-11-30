"""
Façade finder: the modules of a WB 2.0 façade from the size of the façade.

Problem
-------
Given the width, height and depth ``L = (L_x, L_y, L_z)`` of a façade of cut
modules (``01_Symmetric_Waterbomb``, ``notebooks/WB_façade.ipynb``,
``waterbomb.symmetric.facade_cut``), find the unit counts ``(n_x, n_y)`` and
the module ``a, b, c, gamma`` for prescribed offsets ``(e_x, e_y)`` (zero for
the façade module) and plate thickness ``h``, such that the façade built by
``facade_view.facade_pieces`` measures exactly ``L`` and passes the checks of
the façade: the slit and the countersunk screw on the half of facet VII,
placed from node V.

Forward model, read off the façade code
---------------------------------------
The façade is the flat assembly (theta = 0, c = a / (1 + sin g)) with its
modules cut along x at the slit start, so it has the spacing of the flat
assembly, ``S_x = P_x`` and ``S_y = P_y`` of ``assembly_finder``.  Its size
(``facade_cut.facade_size``) is::

    L_x = 2 n_x S_x,     L_y = 2 n_y S_y,     L_z = z + 2h

The depth is that of the cut module, from the central zone at z = 0 to the
upper face of the extended facet IV, one plate more than the ``TM`` envelope
``z + h`` the assembly finder sizes.  The façade ``(L_x, L_y, L_z)`` is
therefore the finder target ``(L_x, L_y, L_z - h)`` (``finder_target``), and
with prescribed offsets every count has exactly one module::

    z     = L_z - 2h
    gamma = arccos( (L_z - h) / hypot(S_x - 2 e_x, 2 L_z - 3h) ) - arctan2(2 L_z - 3h, S_x - 2 e_x)
    a     = z (1 + sin g) / cos g,     c = z / cos g
    w     = (S_y - 2 e_y) z / (z + h),     b = hypot(w, z)

with ``S_x = L_x / (2 n_x)`` and ``S_y = L_y / (2 n_y)``.  It exists when
``S_x - 2 e_x > L_z - h`` and ``S_y > 2 e_y``.  The fold angle depends on the
width and ``n_x`` only, the crease ``b`` on the height and ``n_y`` only.

The cut module, the piece that is cast, measures (checked on the package
mesh, ``piece_box``)::

    L^M = (2 S_x, 2 (S_y - e_y), z + 2h) = (L_x / n_x, L_y / n_y - 2 e_y, L_z)

so a mould limit ``L^M <= L^M_max`` bounds the counts alone,
``n_x >= L_x / L^M_x,max`` and ``n_y >= L_y / (L^M_y,max + 2 e_y)``, and not
the fold angle as it does for the slab of ``assembly_finder``.

Checks of a count
-----------------
existence (above), the mould on the cut module, the optional limits of the
assembly finder on ``gamma``, ``a``, ``b`` and ``t_V`` (``Design.violations``),
and the checks of the façade on the module built by the package:
``TMS.check_slit`` and ``facade_cut.bolt_check`` (the screw from node V).  The
brackets and the bars are left out (user, 2026-10-28: "just let the module and
the bolts").
Each count has one module, so the checks are exact per count; nothing is
scored.  ``suggest_counts`` lists the admissible counts fewest pieces first,
as ``assembly_finder.suggest_counts`` does.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np

import assembly_finder as af                      # adds PhD/01_Symmetric_Waterbomb to sys.path
from waterbomb.symmetric import facade_cut as fc
from waterbomb.symmetric import facade_view as fv

#: design point of the façade: the screw diameter comes from it
DESIGN = "WB_FASSADE"
#: screw on the half of facet VII from node V: facade_cut.FACADE_BOLT (e_b 40 mm, d1 0, on the vertical lines
#: x = (m + 1/2) S_x, d2 derived)
BOLT = dict(fc.FACADE_BOLT)
OUT = af.HERE.parent / "outputs" / "facade"


# ─── forward model ──────────────────────────────────────────────────────────

def finder_target(L, h=af.DEFAULT_H):
    """Target of ``assembly_finder`` for the façade ``L``: the depth less one
    plate, since the cut module is ``z + 2h`` deep and the ``TM`` envelope ``z + h``."""
    L_x, L_y, L_z = (float(v) for v in L)
    return L_x, L_y, L_z - h


def facade_dimensions(design):
    """Closed-form size of the façade ``(2 n_x S_x, 2 n_y S_y, z + 2h)``."""
    S_x, S_y = design.pitch
    return 2.0 * design.n_x * S_x, 2.0 * design.n_y * S_y, design.z_corner + 2.0 * design.h


def piece_box(design):
    """Size of the cut module ``(2 S_x, 2 (S_y - e_y), z + 2h)``, the piece that is cast."""
    S_x, S_y = design.pitch
    return 2.0 * S_x, 2.0 * (S_y - design.e_y), design.z_corner + 2.0 * design.h


# ─── inverse ────────────────────────────────────────────────────────────────

def solve(L, n_x, n_y, e_x=0.0, e_y=0.0, h=af.DEFAULT_H):
    """The module of the façade ``L`` with ``n_x x n_y`` units at the offsets
    ``(e_x, e_y)``: ``assembly_finder.solve_fixed_offsets`` on ``finder_target``.
    Exact by construction; raises ``ValueError`` when no module exists."""
    if float(L[2]) <= 2.0 * h:
        raise ValueError(f"L^A_z = {float(L[2]):g} must exceed 2h = {2.0 * h:g}: the cut module is z + 2h deep")
    d = af.solve_fixed_offsets(finder_target(L, h), e_x, e_y, h, n_x, n_y)
    d.method = "facade"
    return d


def module(design, name=DESIGN, bolt=None, thick=False):
    """The package module of the design with the screw on facet VII: every
    stage up to the TMSE (the slit is checked there) and the screw checked; a
    ``ValueError`` names the check that fails.  thick: facets V and VI as thick
    as VII where they have no contact (``facade_view.thick_plan``)."""
    wb = fc.design(name, **design.kwargs())
    b = dict(BOLT, **(bolt or {}))
    fc.set_facade_bolt(wb, b["e_b"], b["d1"], b["d2"], b.get("vertical"))
    fc.set_facade_thick(wb, thick)
    fc.bolt_check(wb)
    return wb


def _mould(design, box_max):
    if box_max is None:
        return []
    LM_x, LM_y, _ = piece_box(design)
    out = []
    if LM_x > box_max[0] + 1e-9:
        out.append(f"mould L^M_x {LM_x:.0f} > {box_max[0]:g}")
    if LM_y > box_max[1] + 1e-9:
        out.append(f"mould L^M_y {LM_y:.0f} > {box_max[1]:g}")
    return out


def check(design, box_max=None, name=DESIGN, bolt=None, **limits):
    """Every condition of one count: ``(problems, wb)``, the list of what fails
    (empty when the count is admissible) and the package module (``None`` when
    the façade checks fail).  ``box_max`` is the mould of the cut module,
    ``limits`` those of ``Design.violations`` (``gamma_bounds``, ``a_max``,
    ``b_max``, ``t_min``)."""
    problems = _mould(design, box_max) + design.violations(**limits)
    try:
        wb = module(design, name, bolt)
    except ValueError as err:
        return problems + [str(err)], None
    return problems, wb


#: short name of a failed condition, from the start of its message
_LABELS = [(r"^mould L\^M_x", "mould L^M_x"), (r"^mould L\^M_y", "mould L^M_y"),
           (r"^gamma .* outside", "fold angle outside the window"), (r"^a .* > ", "a > a_max"),
           (r"^b .* > ", "b > b_max"), (r"^t_V ", "t_V < t_min"), (r"^e_[xy] ", "negative offset"),
           (r"^no fold angle gives", "no module, S_x - 2 e_x <= L^A_z - h"),
           (r"reached only at gamma = 0", "no module, gamma = 0"),
           (r"leaves no room for w", "no module, S_y <= 2 e_y"), (r"^L\^A_z .* must exceed 2h", "no module, L^A_z <= 2h"),
           (r"^TMS slit not valid", "slit"), (r"^bolt on facet VII not valid: clearance", "screw on facet VII, clearance"),
           (r"^bolt on facet VII not valid: the countersink", "screw on facet VII, countersink")]


def label(reason):
    """Short name of the condition a ``reason`` of ``enumerate_counts`` reports."""
    import re

    for pattern, name in _LABELS:
        if re.search(pattern, reason):
            return name
    return reason.split(":")[0]


def enumerate_counts(L, h=af.DEFAULT_H, n_x=range(1, 13), n_y=range(1, 13), e_x=0.0, e_y=0.0,
                     box_max=None, name=DESIGN, bolt=None, **limits):
    """Scan ``(n_x, n_y)``: one row per count with its module, the size of the
    cut module, the thinnest facets, the screw clearance and the first
    condition that fails (``reason``, its short name ``limit``, both empty when
    ``admissible``)."""
    import pandas as pd

    return pd.DataFrame(count_rows(L, h, n_x, n_y, e_x, e_y, box_max, name, bolt, **limits))


def count_rows(L, h=af.DEFAULT_H, n_x=range(1, 13), n_y=range(1, 13), e_x=0.0, e_y=0.0,
               box_max=None, name=DESIGN, bolt=None, **limits):
    """The rows of ``enumerate_counts`` as a list of dicts, without pandas
    (Rhino's Python has none)."""
    rows = []
    for nx in n_x:
        for ny in n_y:
            row = dict(n_x=nx, n_y=ny, n_pieces=2 * nx * ny + nx + ny + 1, n_modules=2 * nx * ny,
                       S_x=float(L[0]) / (2 * nx), S_y=float(L[1]) / (2 * ny))
            try:
                d = solve(L, nx, ny, e_x, e_y, h)
            except ValueError as err:
                rows.append(dict(row, admissible=False, reason=str(err), limit=label(str(err))))
                continue
            problems, wb = check(d, box_max, name, bolt, **limits)
            LM = piece_box(d)
            row.update(a=d.a, b=d.b, c=d.c, gamma=d.gamma, gamma_deg=math.degrees(d.gamma), e_x=d.e_x, e_y=d.e_y,
                       LM_x=LM[0], LM_y=LM[1], LM_z=LM[2], t_V=d.t_min, t_VI=d.t["VI"], t_VII=d.t["VII"],
                       clearance=min(fc.bolt_clearance(wb)) if wb is not None else np.nan,
                       admissible=not problems, reason=problems[0] if problems else "",
                       limit=label(problems[0]) if problems else "")
            rows.append(row)
    return rows


def suggest_counts(L, h=af.DEFAULT_H, n_x=range(1, 13), n_y=range(1, 13), e_x=0.0, e_y=0.0,
                   box_max=None, name=DESIGN, bolt=None, top=None, **limits):
    """The admissible counts, fewest pieces first (ties by ``n_x``), with a ``rank``."""
    ok = ranked(enumerate_counts(L, h, n_x, n_y, e_x, e_y, box_max, name, bolt, **limits))
    return ok.head(top) if top else ok


def ranked(df):
    """The admissible rows of ``enumerate_counts``, fewest pieces first (ties by ``n_x``), with a ``rank``."""
    ok = df[df["admissible"]].sort_values(["n_pieces", "n_x", "n_y"]).reset_index(drop=True)
    ok.insert(0, "rank", range(1, len(ok) + 1))
    return ok


def ranked_rows(rows):
    """``ranked`` on the rows of ``count_rows``: the admissible ones, fewest pieces first, each with its ``rank``."""
    ok = sorted((r for r in rows if r["admissible"]), key=lambda r: (r["n_pieces"], r["n_x"], r["n_y"]))
    return [dict(r, rank=k) for k, r in enumerate(ok, start=1)]


def design_of(row, L, h=af.DEFAULT_H):
    """The Design behind one row of ``suggest_counts`` / ``enumerate_counts``."""
    return solve(L, int(row["n_x"]), int(row["n_y"]), float(row["e_x"]), float(row["e_y"]), h)


def verify(design, wb=None, tol=1e-6):
    """Place the cut pieces of the façade (``facade_view.facade_pieces``) and
    measure their bounding box against the closed form."""
    wb = module(design) if wb is None else wb
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    pieces = fv.facade_pieces(wb, design.n_x, design.n_y)
    for t in {q["type"] for q in pieces}:
        X, _ = fv.cut_module_mesh(wb, part=t)
        for q in pieces:
            if q["type"] == t:
                lo, hi = np.minimum(lo, X.min(axis=0) + q["b"]), np.maximum(hi, X.max(axis=0) + q["b"])
    closed = np.array(facade_dimensions(design))
    measured = hi - lo
    dev = measured - closed
    return dict(dimensions=tuple(closed), measured=tuple(measured), deviation=tuple(dev),
                pieces=len(pieces), ok=bool(np.abs(dev).max() < tol))


# ─── tables, page, export ───────────────────────────────────────────────────

def count_table(df, top=None):
    """Markdown table of ``suggest_counts``."""
    rows = ["| rank | $n_x \\times n_y$ | pieces | $\\gamma$ [°] | $a$ [mm] | $b$ [mm] | $c$ [mm] "
            "| $L^{\\mathrm{M}}_x \\times L^{\\mathrm{M}}_y$ [mm] | $t_{\\mathrm{V}}$, $t_{\\mathrm{VI}}$ (slit facet), $t_{\\mathrm{VII}}$ [mm] "
            "| screw clearance [mm] |", "|" + "---|" * 10]
    for r in (df.head(top) if top else df).itertuples():
        rows.append(f"| {r.rank} | {r.n_x} x {r.n_y} | {r.n_pieces} | {r.gamma_deg:.1f} | {r.a:.1f} | {r.b:.1f} "
                    f"| {r.c:.1f} | {r.LM_x:.0f} x {r.LM_y:.0f} | {r.t_V:.1f}, {r.t_VI:.1f}, {r.t_VII:.1f} | {r.clearance:.1f} |")
    return "\n".join(rows)


def _spans(values):
    """Sorted integers as runs, ``[1, 2, 3, 5] -> "1-3, 5"``."""
    out, run = [], [values[0]]
    for v in values[1:]:
        if v == run[-1] + 1:
            run.append(v)
        else:
            out.append(run)
            run = [v]
    out.append(run)
    return ", ".join(f"{r[0]}" if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in out)


def rejected_table(df):
    """Markdown table of the counts without a module that passes, grouped by
    the first condition that fails, the counts written ``n_x x n_y`` runs."""
    bad = df[~df["admissible"]]
    rows = ["| first condition that fails | counts $n_x \\times n_y$ |", "|---|---|"]
    for lim, grp in bad.groupby("limit", sort=False):
        per_x = grp.groupby("n_x")["n_y"].apply(lambda s: _spans(sorted(s)))
        rows.append(f"| {lim} | " + "; ".join(f"{nx} x {ys}" for nx, ys in per_x.items()) + " |")
    return "\n".join(rows)


def design_table(design, L):
    """Markdown table: the module found, the size of the façade in closed form
    and measured on the placed pieces."""
    v = verify(design)
    S_x, S_y = design.pitch
    LM = piece_box(design)
    rows = ["| quantity | value |", "|---|---|",
            f"| units $n_x \\times n_y$, pieces | {design.n_x} x {design.n_y}, "
            f"{2 * design.n_x * design.n_y + design.n_x + design.n_y + 1} |",
            f"| $a$, $b$, $c$ [mm] | {design.a:.2f}, {design.b:.2f}, {design.c:.2f} |",
            f"| $\\gamma$ [rad], [°] | {design.gamma:.4f}, {math.degrees(design.gamma):.2f} |",
            f"| $e_x$, $e_y$, $h$ [mm] | {design.e_x:g}, {design.e_y:g}, {design.h:g} |",
            f"| $z^{{\\urcorner}}$, $w^{{\\urcorner}}$ [mm] | {design.z_corner:.2f}, {design.w_corner:.2f} |",
            f"| $S_x$, $S_y$ [mm] | {S_x:.2f}, {S_y:.2f} |",
            f"| cut module $L^{{\\mathrm{{M}}}}$ [mm] | {LM[0]:.1f} x {LM[1]:.1f} x {LM[2]:.1f} |",
            f"| façade target $L^{{\\mathrm{{A}}}}$ [mm] | {L[0]:.1f} x {L[1]:.1f} x {L[2]:.1f} |",
            f"| façade, closed form [mm] | {v['dimensions'][0]:.3f} x {v['dimensions'][1]:.3f} x {v['dimensions'][2]:.3f} |",
            f"| façade, placed pieces [mm] | {v['measured'][0]:.3f} x {v['measured'][1]:.3f} x {v['measured'][2]:.3f} |",
            f"| largest deviation [mm] | {max(abs(x) for x in v['deviation']):.1e} |"]
    return "\n".join(rows)


def page_values(design, wb):
    """Slider values of the façade page for the design (gamma in degrees)."""
    B = fc.bolt_params(wb)
    return dict(a=design.a, b=design.b, gamma=math.degrees(design.gamma), e_x=design.e_x, e_y=design.e_y,
                h=design.h, e_b=B["e_b"], d1=B["d1"], d2=B["d2"], vertical=int(B["vertical"]), d_b=float(wb.d_b),
                n_x=int(design.n_x), n_y=int(design.n_y), thick=int(fc.facade_thick(wb)))


def page(design, wb=None, key=None):
    """The 3D page of the façade (``facade_view.page``) with the module found."""
    wb = module(design) if wb is None else wb
    return fv.page(wb, page_values(design, wb), key=key, fixing=False,
                   title=f"Façade {design.n_x} x {design.n_y}, module found")


def file_stem(L, n_x, n_y):
    """Name of the files of one façade, facade_<L^A_x>x<L^A_y>x<L^A_z>_<n_x>x<n_y>, the size rounded to the mm."""
    return f"facade_{round(L[0])}x{round(L[1])}x{round(L[2])}_{int(n_x)}x{int(n_y)}"


def export(design, L, out=OUT, wb=None):
    """Write the design (JSON) and the standalone 3D page of the façade to
    ``out``; returns the two paths.  The JSON key ``page_values`` starts the
    façade panel of ``WB_façade.ipynb`` at the module found,
    ``facade_view.controls(values=...)``; the façade is the modules and the
    screws, without the brackets and the bars."""
    wb = module(design) if wb is None else wb
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = file_stem(L, design.n_x, design.n_y)
    instr, _ = af.rectangle_instructions(design.n_x, design.n_y)
    data = dict(target=dict(LA_x=L[0], LA_y=L[1], LA_z=L[2]), method=design.method, n_x=design.n_x, n_y=design.n_y,
                WaterbombModule=design.kwargs(), facade_bolt=fc.bolt_params(wb),
                derived=dict(z_corner=design.z_corner, w_corner=design.w_corner, S_x=design.pitch[0],
                             S_y=design.pitch[1], piece_box=piece_box(design), facet_thickness=design.t),
                verify=verify(design, wb)["measured"], instructions=instr,
                page_values=page_values(design, wb))
    j = out / f"{stem}.json"
    j.write_text(json.dumps(data, indent=1))
    p = fv.save(page(design, wb), out / f"{stem}.html")
    return j, p


# ─── command line ───────────────────────────────────────────────────────────

def _cli(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="modules of a WB 2.0 façade from its width, height and depth")
    p.add_argument("L", nargs=3, type=float, metavar=("L_x", "L_y", "L_z"))
    p.add_argument("--h", type=float, default=af.DEFAULT_H)
    p.add_argument("--ex", type=float, default=0.0)
    p.add_argument("--ey", type=float, default=0.0)
    p.add_argument("--mould", type=float, nargs=2, default=None, metavar=("LM_x", "LM_y"))
    p.add_argument("--nmax", type=int, nargs=2, default=(12, 12))
    p.add_argument("--top", type=int, default=10)
    a = p.parse_args(argv)
    df = suggest_counts(a.L, a.h, range(1, a.nmax[0] + 1), range(1, a.nmax[1] + 1), a.ex, a.ey, a.mould, top=a.top)
    cols = ["rank", "n_x", "n_y", "n_pieces", "gamma_deg", "a", "b", "c", "LM_x", "LM_y", "t_V", "t_VI", "t_VII", "clearance"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.1f}") if len(df) else "no admissible count")


if __name__ == "__main__":
    _cli()
