"""
slab_capacity - one design of the free bolted family against the RC slab, from the mid-span M-k with mean values

One-way along y on two walls, as the section model is (statically determinate, Spartali 2024 Eq. 3.45). The module comes from
assembly_finder.solve_closed_form, so the L_x and L_y of the design are exactly those of the floor (user, 2026-11-06), and every
quantity per m2 and the moments use the span L_y of the design. One curve per design, with the material of wb_material():

    M_R   the peak of the curve per width [kN m/m]
    w     beam_deflection on the same curve under own weight + q, unfactored [mm]; inf when the moment is above the curve

w_table holds w at W_LEVELS levels of the moment up to M_R, so that another q or RC slab needs no new curve. The first roving
or concrete failure is kept as a column. The manufacturing rules are closed forms and need no curve.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..", "..")                         # the repository root: stage 02 (assembly finder), stage 09 (slab_lca)
for p in (os.path.join(HERE, "..", "..", "09_life_cycle_assessment", "scripts"), os.path.join(REPO, "1_geometry", "02_assembly_design", "scripts"), HERE):
    sys.path.insert(0, p)
import assembly_finder as af  # noqa: E402
import slab_inputs  # noqa: E402
import slab_lca  # noqa: E402
import slab_section as ss  # noqa: E402

OUTPUT_DIR = os.path.join(HERE, "..", "output", "Slab_Comparison")
INPUTS = slab_inputs.load()
slab_lca.apply_inputs(INPUTS)
W_LEVELS = 120
GAMMA_C = 24.0e-6              # weight density of the LC3 concrete [N/mm3]
L, LX = float(INPUTS["L_y"]), float(INPUTS["L_x"])
Q = float(INPUTS["q"]) * 1e-3
MODULE_KG_MAX = INPUTS["module_kg"]
MIN_UNITS = INPUTS["min_units"]
MAX_UNITS = (int(INPUTS["nx_max"]), int(INPUTS["ny_max"]))     # the largest n_x and n_y
T_MIN = INPUTS["t_min"]
LM_MAX = (INPUTS["lm_x"], INPUTS["lm_y"], INPUTS["lm_z"])
COVER, T_GRID = INPUTS["cover"], INPUTS["t_grid"]
COVER_B = float(INPUTS["cover_b"])          # clear distance of the lowest layer to the underside (user, 2026-11-06)
GAP = float(INPUTS["layer_gap"])            # clear distance between two textile layers (user, 2026-11-06)
M_OVER = float(INPUTS["m_over"])
S_GRID = float(slab_lca.MODEL["textile"]["spacing_mm"])      # the grid of the built modules, 12.7 mm
S_MIN, S_MAX, S_STEP = 10.0, 20.0, 2.5   # least and largest spacing of the rovings and its step [mm] (user, 2026-11-06)
N_S = int(round((S_MAX - S_MIN) / S_STEP))
L_STEP = 10.0                  # step of the assembly size L_x, L_y [mm]
# name, first, step, steps. e_x sets the fold angle gamma, A_f the area of a warp roving over that of the 3200 tex roving, n_E the extra layers in the strip 2 e_x,
# e_h the thickening of that strip, s_W the spacing of the square grid of the full layer in the webs and top flanges, the extra layers in the strip on the s_F of their module;
# s_F, that of the full layer in the bottom flange 2 e_x, is not searched, evaluate tunes it per row of units along the span (user, 2026-11-06).
# L_x and L_y are those of the floor, not searched. One full layer, n_L = 1 (user, 2026-11-06)
def set_bounds(i):
    """The intervals of L_z, h and e_h from the inputs, and the search variables on their steps."""
    global LZ_MIN, LZ_MAX, H_MIN, H_MAX, E_H_MIN, E_H_MAX, EX_MIN, EX_MAX, SEARCH_VARIABLES
    LZ_MIN, LZ_MAX = float(i["L_z_min"]), float(i["L_z_max"])
    H_MIN, H_MAX = float(i["h_min"]), float(i["h_max"])     # h >= h_min, the guided search keeps h = h_min (user, 2026-11-10)
    E_H_MIN, E_H_MAX = float(i["e_h_min"]), float(i["e_h_max"])
    EX_MIN, EX_MAX = max(20.0, float(i.get("e_x_min", 20.0))), float(i.get("e_x_max", 600.0))     # e_min = 20 mm of the finder below
    steps = lambda lo, hi: max(0, int(round((hi - lo) / 5.0)))  # noqa: E731
    SEARCH_VARIABLES = (("L_z", LZ_MIN, 5.0, steps(LZ_MIN, LZ_MAX)), ("h", H_MIN, 5.0, steps(H_MIN, H_MAX)), ("e_h", E_H_MIN, 5.0, steps(E_H_MIN, E_H_MAX)), ("e_x", EX_MIN, 5.0, steps(EX_MIN, EX_MAX)),
                        ("n_x", 1.0, 1.0, 11), ("n_y", 1.0, 1.0, 11), ("n_E", 0.0, 1.0, 12), ("A_f", 1.0, 0.5, 6), ("s_W", S_MIN, S_STEP, N_S))


EX_TOL = 0.01                  # e_x of a design comes back from the finder's closed form a few micrometres off its step


def in_bounds(L_z, h, e_h, e_x=None):
    """L_z, h, e_h and e_x inside the intervals of the inputs."""
    tol = 1e-9
    return (LZ_MIN - tol <= L_z <= LZ_MAX + tol and H_MIN - tol <= h <= H_MAX + tol and E_H_MIN - tol <= e_h <= E_H_MAX + tol
            and (e_x is None or EX_MIN - EX_TOL <= e_x <= EX_MAX + EX_TOL))


set_bounds(INPUTS)
COLUMNS = ("L_x", "L_y", "L_z", "h", "e_h", "gamma", "e_y", "n_x", "n_y", "n_L", "n_E", "A_f", "s_F", "s_W", "s_E", "s_E_eff", "e_h_eff", "s_eff", "n_E_eff", "t_f", "tuned", "share_w", "a", "b", "e_x", "c", "width", "t_eq", "h_t", "lap_VI", "ratio", "ratio_e", "module_kg", "bars", "M_R", "M_tot", "M_first", "w",
           "bolts_m2", "pieces", "gwp", "cost")


def set_floor(i):
    global L, LX, Q
    L, LX, Q = float(i["L_y"]), float(i["L_x"]), float(i["q"]) * 1e-3


def m_ed(g_self, span=None):
    """Design moment of the one-way strip under its own weight g_self [kN/m2] and q, EN 1990 eq. 6.10: (1.35 g + 1.5 q) L^2 / 8 [kN m/m]. span L_y [mm], the floor by default."""
    span = L if span is None else span
    return (1.35 * g_self + 1.5 * Q * 1e3) * (span * 1e-3)**2 / 8.0


def spread(i=None):
    """True when the layers of the strip lie on one even pitch over h + e_h (strip_layers = spread, user, 2026-11-27)."""
    i = INPUTS if i is None else i
    return str(i.get("strip_layers", "low")) == "spread"


def floor_suffix(i=None):
    """Empty for the default floor, whose search is family.csv, otherwise the values that change the M-k results."""
    i = INPUTS if i is None else i
    tail = ("" if uniform(i) is False else "_uniform") + ("_spread" if spread(i) else "")
    if all(float(i[k]) == float(slab_inputs.DEFAULTS[k]) for k in slab_inputs.FLOOR):
        return tail
    return "_" + "_".join(f"{k}{float(i[k]):g}" for k in slab_inputs.FLOOR) + tail


def uniform(i=None):
    """True when every module of the assembly takes the same reinforcement, the input reinforcement = uniform (user, 2026-11-13)."""
    i = INPUTS if i is None else i
    return str(i.get("reinforcement", "tailored")) == "uniform"


def unit_counts():
    """Every grid n_x x n_y the search covers: from the least counts whose modules fit L^M_x, L^M_y (e_y at its least), at least MIN_UNITS
    each, up to the largest grid of the inputs, n_x <= nx_max and n_y <= ny_max."""
    nx = next((n for n in range(int(MIN_UNITS), 200) if LX / n <= LM_MAX[0]), None)
    ny = next((n for n in range(int(MIN_UNITS), 200) if L / n - 2.0 * 20.0 <= LM_MAX[1]), None)
    if nx is None or ny is None:
        return []
    return [(a, b) for a in range(nx, int(MAX_UNITS[0]) + 1) for b in range(ny, int(MAX_UNITS[1]) + 1)]


def grids_text(pairs):
    if not pairs:
        return "no grid: the largest n_x, n_y are below the least that the module size allows"
    xs, ys = sorted({p[0] for p in pairs}), sorted({p[1] for p in pairs})
    return f"n_x {xs[0]} to {xs[-1]}, n_y {ys[0]} to {ys[-1]}, {len(pairs)} grids"


ACTIVE = [os.environ.get("SLAB_FAMILY") or None]     # the archive of the open run of the page (slab_runs), else family<floor>.csv


def family_path(i=None):
    """The archive of the designs: of the open run, or of a run that writes it, else the stored search of the floor of the inputs i."""
    if i is None and ACTIVE[0]:
        return ACTIVE[0]
    return os.path.join(OUTPUT_DIR, f"family{floor_suffix(i)}.csv")


def _value(r, k, default):
    """A variable of a design, the default for the rows evaluated before it was a variable."""
    v = r.get(k, default)
    return default if v is None or v != v else float(v)


def area_factor(r):
    return _value(r, "A_f", 1.0)


def flange_spacing(r):
    """s_F, the grid of the full layer in the bottom flange 2 e_x, the tension zone at mid-span; tuned per row of units along the span."""
    return _value(r, "s_F", S_GRID)


def web_spacing(r):
    """s_W, the grid of the full layer in the webs and the top flanges."""
    return _value(r, "s_W", flange_spacing(r))


def strip_spacing(r):
    """The grid of the extra layers in the strip 2 e_x: s_F, the grid of the bottom flange of the module (user, 2026-11-10: "s_E and s_F should
    be the same, just let s_F and s_W"); a stored s_E is not read."""
    return flange_spacing(r)


def strip_thickening(r):
    return _value(r, "e_h", 0.0)


def span(r):
    """L_x and L_y of the assembly of a design."""
    return _value(r, "L_x", LX), _value(r, "L_y", L)


WB_KEYS = dict(E_c="wb_E_c", f_c="wb_f_c", f_t="wb_f_t", G_F="wb_G_F", s="wb_s", E_r="wb_E_r", f_ru="wb_f_ru", A_warp="wb_A_warp")


def wb_material():
    """LC3 and the carbon rovings of the waterbomb from the inputs (user, 2026-11-06), the laws of the section model; eps_cu is given in per mille."""
    return dict(ss.LC3, **{k: float(INPUTS[v]) for k, v in WB_KEYS.items()}, eps_cu=float(INPUTS["wb_eps_cu"]) * 1e-3)


def roving_area(r, s):
    """Warp roving area A_f x 1.85 mm2 smeared over the grid s: the rovings keep the heights of the 12.7 mm grid, a wider grid has fewer per width."""
    return wb_material()["A_warp"] * area_factor(r) * S_GRID / s


def material(r):
    """LC3 with the warp rovings of the bottom flange."""
    return dict(wb_material(), A_warp=roving_area(r, flange_spacing(r)))


CUT_F = (0.002, 0.998)        # the mid-span cut of each module (user, 2026-11-06): the full module E at the middle of the unit, f = |y|/s_y = 0,
                               # the module of the two half modules at the end of the unit, f = 1; each holds the stretch of the span nearest to it


def section(r, s_f=None, y_0=0.5, solids=None):
    """The section of one period at the cut y_0 of the unit (0.5 mm: its middle), with the full and the quarter modules the cut crosses:
    full layer in the bottom flanges on s_f (by default s_F), in the webs and top flanges on s_W, extra layers on s_F.
    sec.share_w is the share of the full-layer rovings in the webs and top flanges."""
    m = material(dict(r, s_F=flange_spacing(r) if s_f is None else s_f))
    sec = ss.folded(r, n_l=r["n_L"], y_0=y_0, m=m, n_z=200, n_e=r["n_E"], e_h=strip_thickening(r), a_e=roving_area(r, strip_spacing(r)), solids=solids,
                    cover=COVER_B, cover_top=COVER, gap=GAP, t_layer=t_grid(area_factor(r)), t_x=facet_thickening(r),       # the lowest layer at least c_b above the underside (user, 2026-11-06)
                    spread=spread())
    web = ~sec.is_flange & ~sec.is_strip
    sec.a_r[web] = roving_area(r, web_spacing(r))
    n_full = int((~sec.is_strip).sum())
    sec.share_w = float(web.sum() / n_full) if n_full else 0.0
    return sec, m


def lca_terms(r, area_l, area_e, share_w, s_f=None, s_e=None):
    """The textile of wb_per_m2: the full layer in the bottom flange on s_f (the mean over the rows), in the webs and top flanges on s_W, the extra layers on s_F (s_e, their mean)."""
    return dict(warp=area_factor(r), spacing=flange_spacing(r) if s_f is None else s_f, strip_area=area_e, strip_spacing=strip_spacing(r) if s_e is None else s_e, web_area=area_l * share_w, web_spacing=web_spacing(r))


def m_required(span=None):
    """m_Ed of the static system: the applied loads q with 1.5, EN 1990 eq. 6.10, at the span [kN m/m]; one value for both slabs (user, 2026-11-06).
    The own weight is on the side of the capacity, see m_own."""
    span = L if span is None else span
    return 1.5 * Q * 1e3 * (span * 1e-3)**2 / 8.0


def m_own(g_self, span=None):
    """The moment of the own weight with 1.35 at mid-span [kN m/m]; M_R = M_R,section - m_own."""
    span = L if span is None else span
    return 1.35 * g_self * (span * 1e-3)**2 / 8.0


def t_grid(a_f=1.0):
    """Height of one grid: the roving keeps its shape, so the height grows with the square root of its area (assumed)."""
    return T_GRID * math.sqrt(a_f)


def t_cast_min(n_l, a_f=1.0):
    """The smallest t_cast that holds all layers: n_l grids and n_l + 1 equal clear distances, each at least the cover and the one to the
    underside at least c_b, not below the casting limit t_min."""
    return max(T_MIN, n_l * t_grid(a_f) + (n_l + 1) * max(COVER, COVER_B) + max(0, n_l - 1) * max(0.0, GAP - max(COVER, COVER_B)))


def strip_layers(n_e):
    """The layers the strip must have room for, the full layer and the extra layers."""
    return n_e + 1


def t_cast_strip(n_e, a_f=1.0, h=None):
    """h + e_h that holds the full layer at h/2 and n_e extra layers on the pitch t_grid + the clear distance of the layers from it, first below it
    down to c_b above the underside, then above it with the cover below the top (moment_curvature.folded with cover); h None, or the layers
    spread (strip_layers = spread): all n_e + 1 layers evenly, n_s t_grid + (n_s - 1) gap + c + c_b."""
    if spread():
        h = None
    t = t_grid(a_f)
    if h is None:
        n_s = strip_layers(n_e)
        return max(T_MIN, n_s * t + (n_s - 1) * GAP + COVER + COVER_B)
    p = t + GAP
    below = max(0, math.floor((h / 2.0 - COVER_B - t / 2.0) / p + 1e-9))
    return max(T_MIN, h if n_e <= below else h / 2.0 + (n_e - below) * p + COVER + t / 2.0)


def strip_ratio(r):
    """The extra layer per floor area: 2 e_x x 2 (b + e_y) of one full module, I + e_x b of the four quarters."""
    lx, ly = span(r)
    return 4.0 * r["e_x"] * (r["b"] + r["e_y"]) / (lx * ly / (2.0 * r["n_x"] * r["n_y"]))


def t_v(h, gamma, b, l_z):
    """The thinnest facet of the vertical extrusion, facet V, h |n_z|; facet II is slightly thicker."""
    z = l_z - h
    return h * math.sin(gamma) * math.sqrt(b**2 - z**2) / b


H_T_STEP = 0.5                 # the thickening h_t of the steep facets on steps of [mm]


def nx_v(gamma, b, l_z, h):
    """|n_x| of facet V, n_V = (cos g sqrt(b^2 - z^2) / b, z / b, sin g sqrt(b^2 - z^2) / b) with z = L_z - h; facet II has n = (cos g, 0, sin g)."""
    z = l_z - h
    return math.cos(gamma) * math.sqrt(b**2 - z**2) / b


def facet_thickening(r):
    """h_t, the least extrusion of the steep facets II and V along x, towards the centre of their module (-x in the upper right quarter, mirrored in
    the others), on their upper face, which no neighbouring module touches (user, 2026-11-10). An extrusion h_t along x adds h_t |n_x| to the
    thickness of a facet, so facet V holds its layers when t_V + h_t |n_x,V| >= t_cast; h is never raised for it."""
    if "L_z" not in r:                                  # a design of the page without its depth: the stored h_t, if any
        v = r.get("h_t")
        return float(v) if v is not None and np.isfinite(float(v)) else 0.0
    need = t_cast_min(r.get("n_L", 1), area_factor(r)) - t_v(r["h"], r["gamma"], r["b"], r["L_z"])
    return max(0.0, math.ceil(need / nx_v(r["gamma"], r["b"], r["L_z"], r["h"]) / H_T_STEP - 1e-9) * H_T_STEP)


def t_v_cast(r):
    """The thinnest facet as cast, facet V: t_V of the vertical extrusion h plus h_t |n_x,V| of the extrusion along x [mm]."""
    if "L_z" not in r:
        return float("nan")
    return t_v(r["h"], r["gamma"], r["b"], r["L_z"]) + facet_thickening(r) * nx_v(r["gamma"], r["b"], r["L_z"], r["h"])


def facet_area(r):
    """Facets II and V of one full module projected on a plane x = const [mm2], so that h_t times it is the concrete the extrusion along x adds:
    per quarter II = c e_y and V = c b / 2 (assembly_finder.module_flat_area), each times its |n_x|."""
    return 4.0 * r["c"] * (math.cos(r["gamma"]) * r["e_y"] + nx_v(r["gamma"], r["b"], r["L_z"], r["h"]) * r["b"] / 2.0)


S_ROUND = 0.1                  # the tuned spacing of the rovings is rounded to this [mm], fine enough for the 5 % band
def module_positions(n, ly):
    """The modules along the span: i = 0 ... 2n at y_i = i L_y / (2n); even i the module of the two half modules on the unit boundary i / 2,
    odd i the full module in the middle of unit (i - 1) / 2. Each holds the stretch y_i -+ L_y / (4n) of the span. Returns (y_i, full, length)."""
    u = ly / n
    return [(i * u / 2.0, i % 2 == 1, (u / 2.0) if 0 < i < 2 * n else u / 4.0) for i in range(2 * n + 1)]


def module_stretch(y, length, ly):
    """The stretch of the span a module holds [mm]: y -+ length/2 inside, from the support to length at the two ends."""
    if y <= 0.0:
        return 0.0, length
    if y >= ly:
        return ly - length, ly
    return y - length / 2.0, y + length / 2.0


def module_needs(n, ly, g):
    """(moment of the own weight with 1.35 at mid-span, m_Ed of the applied loads) of every module i [kN m/m]. m_Ed is the largest over the
    stretch the module holds, at its point nearest mid-span, so the ULS holds along the whole stretch and not only at the cut (user, 2026-11-08);
    M_R = M_R,section - m_own is one value per module, with the own weight of mid-span (user, 2026-11-06)."""
    mo, me = m_own(g, ly), m_required(ly)
    out = []
    for y, _, length in module_positions(n, ly):
        y0, y1 = module_stretch(y, length, ly)
        yc = min(max(ly / 2.0, y0), y1)
        out.append((mo, me * 4.0 * (yc / ly) * (1.0 - yc / ly)))
    return out


def with_spacing(sec, r, s, s_e=None):
    """The section with the full layer of the bottom flange on the spacing s [mm], and the extra layers it keeps on s_e if given."""
    import copy
    c = copy.copy(sec)
    c.a_r = sec.a_r.copy()
    c.a_r[sec.is_flange] = roving_area(r, s)
    if s_e is not None:
        c.a_r[sec.is_strip & (sec.a_r > 0.0)] = roving_area(r, s_e)     # the layers with_layers left out stay out
    c.is_flange = sec.is_flange
    return c


def with_layers(sec, k):
    """The section with only the k lowest extra layers of the strip, the others left out; k >= n_E keeps all."""
    import copy
    c = copy.copy(sec)
    c.a_r = sec.a_r.copy()
    c.a_r[sec.strip_layer > k] = 0.0
    return c


def e_h_of(r, k):
    """The least thickening of the strip that holds the full layer and k extra layers, on the 5 mm steps of e_h, at least e_h,min (user, 2026-11-06)."""
    if k <= 0:
        return E_H_MIN
    return max(E_H_MIN, math.ceil((t_cast_strip(k, area_factor(r), r["h"]) - r["h"]) / 5.0 - 1e-9) * 5.0)


def module_section(r, full, k, solids=None):
    """The mid-span cut of a module with k extra layers on its own thickening e_h_of(r, k), the layers evenly from c_b above the underside to the
    cover below the top of the strip; full the module in the middle of a unit, otherwise the half modules of a unit boundary. One e_h for all
    modules of a row across the floor, the modules of one cut (user, 2026-11-06)."""
    solids = ss.solids_of(r, int(r["n_L"])) if solids is None else solids
    return section(dict(r, n_E=int(k), e_h=e_h_of(r, k)), y_0=CUT_F[0 if full else 1] * ss.periods(solids)[1], solids=solids)


def layers_max(r):
    """The most extra layers a module may have: n_E of the design, and no more than the thickening e_h of the design holds."""
    return max([k for k in range(int(r.get("n_E", 0)) + 1) if e_h_of(r, k) <= strip_thickening(r) + 1e-9] or [0])


def tune_module(sec_of, r, m, need, cap, n_e):
    """The reinforcement of one module with m_Ed <= M_R <= cap m_Ed (user, 2026-11-06): the fewest extra layers k in 0 ... n_e that carry m_Ed
    on the densest grid S_MIN, each k on its own section sec_of(k), the strip thickened only as far as its layers need, then one grid s in
    [S_MIN, S_MAX] for the bottom flange and these layers, found by interpolation in the roving area 1 / s towards the middle of the band.
    With k layers the widest grid carries about what k - 1 layers carry on the densest, so the band is reached, unless the widest grid without
    extra layers is already above it: there the least reinforcement governs. Returns (k, s, M_R,section, mk)."""
    mo, me = need
    runs = {}

    def run(k, s):                                     # M_R / m_Ed, own weight included, and the curve
        key = (k, round(s, 3))
        if key not in runs:
            sec = sec_of(k)
            mk = with_spacing(sec, r, s, s_e=s).moment_curvature(m, n_k=100)
            runs[key] = ((mk["M_R"] / sec.width * 1e-3 - mo) / me, mk)
        return runs[key]

    meets = lambda k: run(k, S_MIN)[0] >= 1.0  # noqa: E731
    if meets(0):
        k = 0
    elif not meets(n_e):
        k = n_e
    else:
        lo, hi = 0, n_e                                # meets(hi), not meets(lo)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if meets(mid):
                hi = mid
            else:
                lo = mid
        k = hi
    a, ra = S_MIN, run(k, S_MIN)[0]
    b, rb = S_MAX, run(k, S_MAX)[0]
    if rb >= 1.0:                                      # the widest grid carries it: in the band, or the least reinforcement governs
        s = S_MAX
    elif ra < 1.0:                                     # even all layers on the densest grid do not carry it
        s = S_MIN
    else:
        s, t = a, 0.5 * (1.0 + cap)
        for _ in range(10):                            # ratio(a) >= 1 > ratio(b)
            u = 1.0 / a + (t - ra) * (1.0 / b - 1.0 / a) / (rb - ra)
            x = round(min(b, max(a, 1.0 / u)) / S_ROUND) * S_ROUND
            if not a < x < b:
                x = round(0.5 * (a + b) / S_ROUND) * S_ROUND
            if not a < x < b:
                break
            rx = run(k, x)[0]
            if rx >= 1.0:
                a, ra, s = x, rx, x
                if rx <= cap:
                    break
            else:
                b, rb = x, rx
    ratio, mk = run(k, s)
    return k, s, ratio * me + mo, mk


def tune_row(secs, r, m, needs, cap):
    """The largest spacing s_F in [S_MIN, S_MAX] with M_R,c = M_R,section,c - m_own,c >= m_Ed,c at every cut c of the row and the smallest
    ratio M_R,c / m_Ed,c at most cap, by M_R about in proportion to the roving area, s -> s min_c(M_R,c / m_Ed,c) / 1.03; needs (m_own, m_Ed) per cut. Returns (s, [M_R,c], [mk_c]); when even S_MIN gives
    too little the densest grid is returned, when S_MAX gives too much the widest."""
    s, seen = min(S_MAX, max(S_MIN, S_GRID)), {}
    for _ in range(5):
        mks = [with_spacing(sec, r, s).moment_curvature(m, n_k=100) for sec in secs]
        Ms = [mk["M_R"] / sec.width * 1e-3 for mk, sec in zip(mks, secs)]
        ratio = min((M - mo) / me for M, (mo, me) in zip(Ms, needs) if me > 0)
        seen[s] = (ratio, Ms, mks)
        if 1.0 <= ratio <= cap:
            break
        s_new = min(S_MAX, max(S_MIN, round(s * ratio / 1.03 / S_ROUND) * S_ROUND))
        if s_new in seen:
            break
        s = s_new
    ok = [k for k, v in seen.items() if v[0] >= 1.0]
    s = max(ok) if ok else min(seen)
    return s, seen[s][1], seen[s][2]


S_UNIFORM_STEP = 0.5           # the grid of the uniform reinforcement is narrowed on this step until every module carries [mm]


def uniform_modules(sec_of, r, m, pos, needs, n, n_max):
    """One reinforcement for every module of the assembly (user, 2026-11-13). The modules in the middle of a unit and those on the unit boundaries
    are each tuned to the largest m_Ed of their kind, the stronger of the two reinforcements (more extra layers, then the narrower grid) goes into
    every module, and its grid is narrowed until both kinds carry their m_Ed. Returns {i: (n_E, s_F, M_R,section, mk)} for i = 0 ... n, as
    tune_module gives per module, so that the rest of evaluate is the same for both."""
    kinds = {}
    for full in (True, False):
        idx = [i for i in range(n + 1) if pos[i][1] == full and needs[i][1] > 0.0]
        if idx:
            i = max(idx, key=lambda j: needs[j][1])
            kinds[full] = (needs[i], tune_module(lambda k, full=full: sec_of(full, k), r, m, needs[i], 1.0 + M_OVER, n_max))
    k = max(t[0] for _, t in kinds.values())
    s = min(t[1] for _, t in kinds.values() if t[0] == k)

    def curves(k, s):
        out = {}
        for full in (True, False):
            sec = sec_of(full, k)
            mk = with_spacing(sec, r, s, s_e=s).moment_curvature(m, n_k=100)
            out[full] = (mk["M_R"] / sec.width * 1e-3, mk)
        return out, all((out[f][0] - need[0]) / need[1] >= 1.0 - 1e-9 for f, (need, _) in kinds.items())

    out, ok = curves(k, s)
    while not ok:
        if s > S_MIN + 1e-9:
            s = max(S_MIN, round((s - S_UNIFORM_STEP) / S_ROUND) * S_ROUND)
        elif k < n_max:
            k, s = k + 1, S_MAX
        else:
            break
        out, ok = curves(k, s)
    return {i: (k, s, out[pos[i][1]][0], out[pos[i][1]][1]) for i in range(n + 1)}


def module_deflection(curves, n, m_mid, L, npts=1201):
    """Mid-span deflection of the simply supported span with the curve of each module: w = int k_i(m(y)) m_unit(y) dy, module i the one whose
    stretch holds y (module_positions); curves[i] for i = 0 ... 2n; m_mid the moment at mid-span; inf when a module is loaded above its peak."""
    y = np.linspace(0.0, L, npts)
    unit = np.minimum(y, L - y) / 2.0
    m_y = 4.0 * m_mid * y * (L - y) / L**2
    idx = np.clip(np.rint(y / (L / (2.0 * n))).astype(int), 0, 2 * n)
    k = np.zeros_like(y)
    for i, mk in enumerate(curves):
        sel = idx == i
        if not sel.any():
            continue
        top = int(np.argmax(mk["M"]))
        k_asc, m_asc = mk["kappa"][:top + 1], np.maximum.accumulate(mk["M"][:top + 1])
        if (m_y[sel] > m_asc[-1]).any():
            return math.inf
        k[sel] = np.interp(m_y[sel], m_asc, k_asc)
    return float(np.trapezoid(k * unit, y))


def flange_thickness(sec):
    """Vertical thickness of the top flange near the end of the period, and of the strip at x = 0 [mm]."""
    from shapely.geometry import LineString
    x = 0.97 * sec.width / 2.0
    cut = lambda v: sec.shape.intersection(LineString([(v, -1e6), (v, 1e6)])).length  # noqa: E731
    return cut(x), cut(0.0)


def evaluate(r):
    """One design: the section at mid-span, the spacing s_F of the full layer in the bottom flange tuned per row of units so that M_R,j meets M_R,req,j,
    the deflection with the curve of each row, and the quantities with the spacing of each row."""
    try:
        return _evaluate_tuned(r)
    except Exception as exc:                            # a geometry the package refuses stays in the table
        return dict(r, status=f"failed: {exc}")


def _evaluate_tuned(r):
    """Every module along the span gets its own s_F, the widest grid with which its mid-span cut carries m_Ed there (user, 2026-11-06)."""
    lx, ly = span(r)
    e_h = strip_thickening(r)
    solids = ss.solids_of(r, int(r["n_L"]))
    s_y = ss.periods(solids)[1]
    secs = []
    for f in CUT_F:
        sec, m = section(r, y_0=f * s_y, solids=solids)
        secs.append(sec)
    n = int(r["n_y"])
    pos = module_positions(n, ly)
    cache = {}

    def sec_of(full, k):                               # the cut of a module with k extra layers on its own e_h
        if (full, k) not in cache:
            cache[(full, k)] = module_section(r, full, k, solids)[0]
        return cache[(full, k)]

    n_max = layers_max(r)
    g = GAMMA_C * quantities(r)["t_eq"] * 1e3          # first pass: every strip on the e_h of the design
    for _ in range(2):                                 # second pass: the own weight of the thickening each module needs
        needs = module_needs(n, ly, g)
        half = {}
        if uniform():
            half = uniform_modules(sec_of, r, m, pos, needs, n, n_max)
        for i in ([] if uniform() else range(n + 1)):  # modules i and 2n - i are alike
            full = pos[i][1]
            if needs[i][1] <= 0.0:                      # the half modules on the supports carry no m_Ed: no extra layer, the widest grid
                mk = with_spacing(sec_of(full, 0), r, S_MAX, s_e=S_MAX).moment_curvature(m, n_k=100)
                half[i] = (0, S_MAX, mk["M_R"] / sec_of(full, 0).width * 1e-3, mk)
            else:
                half[i] = tune_module(lambda k, full=full: sec_of(full, k), r, m, needs[i], 1.0 + M_OVER, n_max)
        tuned = [half[min(i, 2 * n - i)] for i in range(2 * n + 1)]
        n_mods = [t[0] for t in tuned]
        e_hs = [e_h_of(r, k) for k in n_mods]
        e_h_eff = sum(p[2] * e for p, e in zip(pos, e_hs)) / sum(p[2] for p in pos)      # t_eq is linear in e_h
        g_new = GAMMA_C * quantities(dict(r, e_h=e_h_eff))["t_eq"] * 1e3
        if abs(g_new - g) < 1e-6:
            break
        g = g_new
    q = dict(quantities(dict(r, e_h=e_h_eff)), module_kg=quantities(dict(r, e_h=max(e_hs)))["module_kg"])    # the heaviest module for the weight rule
    s_mods = [t[1] for t in tuned]
    M_mods = [t[2] for t in tuned]
    util = min((M - mo) / me for M, (mo, me) in zip(M_mods, needs) if me > 0)     # the module of least M_R / m_Ed over the span
    M_R = util * m_required(ly)                         # own weight included: the M_R that meets m_Ed at mid-span with the margin of the governing module
    M_tot = M_R + m_own(g, ly)                          # the moment of own weight and applied loads it stands for, the scale of w_table
    s_eff = sum(p[2] for p in pos) / sum(p[2] / v for p, v in zip(pos, s_mods))    # the fibre of the flange goes with 1 / s_F, weighted by the stretch of each module
    n_eff = sum(p[2] * k for p, k in zip(pos, n_mods)) / sum(p[2] for p in pos)     # the extra layers per module, weighted by its stretch
    w_e = sum(p[2] * k for p, k in zip(pos, n_mods))
    s_e_eff = w_e / sum(p[2] * k / v for p, k, v in zip(pos, n_mods, s_mods)) if w_e > 0 else strip_spacing(r)   # the extra layers are on the grid of their module
    q = dict(q, area_e=q["ratio_e"] * n_eff)
    width = secs[0].width
    m_load = (GAMMA_C * q["t_eq"] + Q) * ly**2 / 8.0
    u = secs[0].share_w
    lca = {k: slab_lca.wb_per_m2(q["t_eq"], q["area_l"] * (1.0 - u), 1, q["bolts_m2"], k, **lca_terms(r, q["area_l"], q["area_e"], u, s_eff, s_e_eff)) for k in slab_lca.LEVELS}
    curves = [t[3] for t in tuned]
    mk = curves[n]                                      # the module at mid-span
    t_f, _ = flange_thickness(secs[0])
    first = mk["first"]
    return dict(r, L_x=lx, L_y=ly, e_h=e_h, A_f=area_factor(r), s_F=s_mods[n], s_W=web_spacing(r), s_E=s_mods[n], s_E_eff=s_e_eff, e_h_eff=e_h_eff, e_h_mods=";".join(f"{v:g}" for v in e_hs), s_eff=s_eff, t_f=t_f, tuned=7, share_w=u, width=width,
                s_mods=";".join(f"{v:g}" for v in s_mods), M_mods=";".join(f"{v:.2f}" for v in M_mods), n_mods=";".join(str(int(v)) for v in n_mods), n_E_eff=n_eff,
                s_rows=";".join(f"{s_mods[2 * j + 1]:g}" for j in range(n)), M_rows=";".join(f"{M_mods[2 * j + 1]:.2f}" for j in range(n)), M_mid=M_mods[n],
                t_eq=q["t_eq"], h_t=facet_thickening(r), ratio=q["ratio"], ratio_e=q["ratio_e"], module_kg=q["module_kg"], bars=len(secs[0].z_r),
                M_R=M_R, M_tot=M_tot, M_first=(first[2] if first else mk["M_R"]) / width * 1e-3, first=first[0] if first else None,
                w=module_deflection(curves, n, m_load * width, ly), bolts_m2=q["bolts_m2"], pieces=2 * r["n_x"] * r["n_y"] + r["n_x"] + r["n_y"] + 1,  # m_load in N mm per mm of width
                gwp=lca["central"]["gwp"], gwp_low=lca["low"]["gwp"], gwp_high=lca["high"]["gwp"], cost=lca["central"]["cost"], cost_low=lca["low"]["cost"], cost_high=lca["high"]["cost"],
                w_table=[module_deflection(curves, n, (k + 1) / W_LEVELS * M_tot * 1e3 * width, ly) for k in range(W_LEVELS)], reinforcement="uniform" if uniform() else "tailored", status="ok")


def quantities(r):
    """Per floor area of the design: t_eq = V/A_floor with the thickening e_h of the strip, the layer areas, the bolts, and the mass of one module."""
    lx, ly = span(r)
    flat = af.module_flat_area(r["a"], r["b"], r["gamma"], r["e_x"], r["e_y"], r["h"])
    floor_area = lx * ly / (2.0 * r["n_x"] * r["n_y"])
    ratio, ratio_e = flat / floor_area, strip_ratio(r)
    t_eq = flat * r["h"] / floor_area + strip_thickening(r) * ratio_e
    h_t = facet_thickening(r)
    if h_t > 0.0:
        t_eq += h_t * facet_area(r) / floor_area
    area_l, area_e = ratio * r["n_L"], ratio_e * r["n_E"]
    return dict(t_eq=t_eq, ratio=ratio, ratio_e=ratio_e, area_l=area_l, area_e=area_e, area_t=area_l + area_e, module_kg=t_eq * floor_area * 2400e-9,
                bolts_m2=af.n_bolts(r["n_x"], r["n_y"]) / (lx * ly * 1e-6))


def manufacture(r):
    """What the casting needs: t_V, the thinnest facet, the clear distance of the layers in it, the strip h + e_h, and the extents of the module at stage TMSEB,
    L^M of the geometry paper; the strip is thickened upwards, inside the hat, so e_h does not change it."""
    z = r["L_z"] - r["h"]
    h_t = facet_thickening(r)
    t = t_v_cast(r)
    room = math.inf                                     # the room below facet VI is checked in evaluate, where the solids are built anyway
    a_f, e_h = area_factor(r), strip_thickening(r)
    lx, ly = span(r)
    return dict(t_V=t, h_t=h_t, room_VI=room, t_cast=t_cast_min(r["n_L"], a_f), t_cast_e=t_cast_strip(r.get("n_E", 0), a_f, r["h"]), h_e=r["h"] + e_h, gap=(t - r["n_L"] * t_grid(a_f)) / (r["n_L"] + 1),
                LM_x=lx / r["n_x"], LM_y=ly / r["n_y"] - 2.0 * r["e_y"], LM_z=z + 3.0 * r["h"])


def buildable(r):
    m = manufacture(r)
    return (r["module_kg"] <= MODULE_KG_MAX and in_bounds(r["L_z"], r["h"], strip_thickening(r), r.get("e_x")) and MIN_UNITS <= r["n_x"] <= MAX_UNITS[0] and MIN_UNITS <= r["n_y"] <= MAX_UNITS[1] and m["t_V"] >= m["t_cast"] - 1e-9 and m["h_t"] <= m["room_VI"] and m["h_e"] >= m["t_cast_e"]
            and m["LM_x"] <= LM_MAX[0] and m["LM_y"] <= LM_MAX[1] and m["LM_z"] <= LM_MAX[2])


def _key(r):
    """The inputs of a design; s_F follows from the tuning per row."""
    return tuple(round(float(r.get(k, 0)), 6) for k in ("L_z", "h", "gamma", "n_x", "n_y", "n_L", "n_E")) + (round(float(r.get("e_y") or max(20.0, 2.0 * float(r.get("h", 0)))), 6),) + (area_factor(r), web_spacing(r), strip_thickening(r), *span(r))   # s_F and the grid of the extra layers are tuned, not inputs
