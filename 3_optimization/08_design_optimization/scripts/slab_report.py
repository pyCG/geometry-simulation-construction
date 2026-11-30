"""slab_report - the tables of the slab comparison, as HTML for the tabs of slab_app, from the stored family and the curve of the RC slab.

Units: moments kN m/m, deflection mm, area loads kN/m2.
"""
import functools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..", "..")                         # the repository root: stages 02, 05 and 09
for p in (HERE, os.path.join(REPO, "2_simulation", "05_nonlinear_solver"), os.path.join(REPO, "1_geometry", "02_assembly_design", "scripts"), os.path.join(HERE, "..", "..", "09_life_cycle_assessment", "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import assembly_finder as af  # noqa: E402
import slab_capacity as sc  # noqa: E402
import slab_inputs  # noqa: E402
import slab_lca as lca  # noqa: E402
import slab_rc_mk as mk  # noqa: E402
import slab_section as ss  # noqa: E402

OUT = sc.OUTPUT_DIR
KEYS = ("L_x", "L_y", "L_z", "h", "e_h", "e_y", "gamma", "n_x", "n_y", "n_L", "n_E", "A_f", "s_F", "s_W")
GOOD, BAD = "<b style='color:#2a7a2a'>pass</b>", "<b style='color:#cc071e'>fails</b>"
PSI2 = dict(residential=0.3, ceiling=0.0)     # EN 1990 Table A1.1: category A floors 0.3, category H roofs 0
W_LIMIT = 250.0                                # EN 1992-1-1 7.4.1(4): w under the quasi-permanent load at most L/250, a marked check, not a constraint (user, 2026-11-08)


def qp_load():
    """g_2 and psi_2 q_k of the quasi-permanent combination g + g_2 + psi_2 q_k [kN/m2], from the use; q of the inputs = g_2 + q_k."""
    i = sc.INPUTS
    g2, qk = slab_inputs.USES.get(i.get("use", "residential"), (0.0, float(i["q"])))
    g2 = float(i["q"]) - qk                    # a q typed on the page keeps q_k of the use and puts the rest into g_2
    return g2 + PSI2.get(i.get("use", "residential"), 0.3) * qk


def rc_w_qp(r):
    """Deflection of the RC slab under the quasi-permanent load [mm], on its own M-k curve, no creep."""
    m = (r["g_self"] + qp_load()) * 1e-3 * r["L_y"]**2 / 8.0          # N mm per mm of width
    return float(ss.beam_deflection(r["mk"], m * mk.WIDTH, r["L_y"]))


def _json(name):
    with open(os.path.join(OUT, name), encoding="utf8") as fh:
        return json.load(fh)


@functools.lru_cache(maxsize=1)
def _raw():
    d = pd.read_csv(sc.family_path())
    ok = d["status"] == "ok"
    table = np.load(sc.family_path()[:-4] + "_w.npy")[ok.to_numpy()]
    d = d[ok].reindex(columns=[*d.columns, *(c for c in sc.COLUMNS if c not in d)])
    d[list(sc.COLUMNS)] = d[list(sc.COLUMNS)].astype(float)
    for k, v in (("A_f", 1.0), ("s_F", sc.S_GRID), ("e_h", 0.0), ("L_x", sc.LX), ("L_y", sc.L)):
        d[k] = d[k].fillna(v)
    d["s_E"], d["s_W"], d["share_w"], d["s_eff"] = d.s_F, d.s_W.fillna(d.s_F), d.share_w.fillna(0.0), d.s_eff.fillna(d.s_F)
    d["M_tot"] = d.M_tot.fillna(d.M_R)
    return d, table


def deflection(d, table, m):
    """w(m) of the stored table of each design, at its moment m [kN m/m]. Above the peak of its curve inf."""
    x = np.asarray(m / d.M_tot, float) * table.shape[1]                       # the table runs to M_tot, own weight and applied loads
    j = np.clip(np.floor(x).astype(int), 0, table.shape[1] - 1)
    w = np.hstack([np.zeros((len(d), 1)), table])
    r = np.arange(len(d))
    with np.errstate(invalid="ignore"):
        v = w[r, j] + (x - j) * (w[r, j + 1] - w[r, j])
    return np.where((x > table.shape[1]) | ~np.isfinite(v), np.inf, v)     # a module above its peak inside the table is inf too, never NaN


def rules(d):
    """The manufacturing rules: casting, module size, weight, units, and the assembly of the size of the floor."""
    return (d.L_z.between(sc.LZ_MIN - 1e-9, sc.LZ_MAX + 1e-9) & d.h.between(sc.H_MIN - 1e-9, sc.H_MAX + 1e-9) & d.e_h.between(sc.E_H_MIN - 1e-9, sc.E_H_MAX + 1e-9) & d.e_x.between(sc.EX_MIN - sc.EX_TOL, sc.EX_MAX + sc.EX_TOL) & (d.t_V >= d.t_cast) & (d.h + d.e_h >= d.t_cast_e) & (d.LM_x <= sc.LM_MAX[0]) & (d.LM_y <= sc.LM_MAX[1]) & (d.LM_z <= sc.LM_MAX[2])
            & (d.module_kg <= sc.MODULE_KG_MAX) & (d.n_x >= sc.MIN_UNITS) & (d.n_y >= sc.MIN_UNITS) & (d.n_x <= sc.MAX_UNITS[0]) & (d.n_y <= sc.MAX_UNITS[1])
            & (np.abs(d.L_x / sc.LX - 1.0) <= 1e-9) & (np.abs(d.L_y / sc.L - 1.0) <= 1e-9))


def m_required(d, r=None):  # noqa: ARG001
    """The capacity a waterbomb needs: its own design moment at its own span [kN m/m]."""
    return sc.m_required(d.L_y)


def w_reference(d, r):
    """w_RC at the span of each design, the same slenderness L/w as the RC slab."""
    return r["w"] * d.L_y / sc.L


def equivalents(d, r):
    """M_R in the band M_R,req to (1 + m_over) M_R,req, w at most w_RC at the same slenderness, and every manufacturing rule."""
    m_req = m_required(d, r)
    return (d.M_R >= m_req) & (d.M_R <= (1.0 + sc.M_OVER) * m_req), np.isfinite(d.w) & (d.w <= w_reference(d, r)), rules(d)


@functools.lru_cache(maxsize=1)
def stored():
    """The RC slab, the counts and the family with the current inputs: M_R and w against RC, kg CO2-eq and EUR per m2, what the casting needs."""
    d, w_table = _raw()
    d = d.copy()
    used = lambda col: d[col].map(lambda v: max(float(t) for t in str(v).split(";")) if isinstance(v, str) else np.nan)  # noqa: E731
    d["n_E"], d["e_h"] = used("n_mods").fillna(d.n_E), used("e_h_mods").fillna(d.e_h)   # what the modules use, not the allowance the bisection tried
    keep = ~d.duplicated(["L_z", "h", "e_x", "n_x", "n_y", "n_E", "e_h", "A_f", "gwp"])
    d, w_table = d[keep.values], w_table[keep.values]
    d["g_self"] = sc.GAMMA_C * d.t_eq * 1e3
    d["m_load"] = (d.g_self + sc.Q * 1e3) * (d.L_y * 1e-3)**2 / 8.0
    d["w"] = deflection(d, w_table, d.m_load)
    z = d.L_z - d.h
    d["h_t"] = d.h_t.fillna(0.0) if "h_t" in d else 0.0                    # the thickening of the steep facets, slab_capacity.facet_thickening
    d["t_V"] = (d.h * np.sin(d.gamma) + d.h_t * np.cos(d.gamma)) * np.sqrt(d.b**2 - z**2) / d.b     # slab_capacity.t_v_cast: h |n_z,V| + h_t |n_x,V|, on the whole table
    grid = sc.T_GRID * np.sqrt(d.A_f)                                       # slab_capacity.t_grid
    d["t_cast"] = np.maximum(sc.T_MIN, d.n_L * grid + (d.n_L + 1) * max(sc.COVER, sc.COVER_B))
    n_s = d.n_E + 1                                                         # slab_capacity.strip_layers
    p_l = grid + sc.GAP                                                    # slab_capacity.t_cast_strip: the stack from the full layer at h/2
    below = np.maximum(0, np.floor((d.h / 2.0 - sc.COVER_B - grid / 2.0) / p_l + 1e-9))
    d["t_cast_e"] = np.maximum(sc.T_MIN, np.where(d.n_E <= below, d.h, d.h / 2.0 + (d.n_E - below) * p_l + sc.COVER + grid / 2.0))
    d["ratio_e"] = 4.0 * d.e_x * (d.b + d.e_y) / (d.L_x * d.L_y / (2.0 * d.n_x * d.n_y))
    d["area_l"], d["area_e"] = d.ratio * d.n_L, d.ratio_e * d.n_E_eff.fillna(d.n_E)        # extra layers as each module has them
    d["area_t"] = d.area_l + d.area_e
    d["gap"] = (d.t_V - d.n_L * grid) / (d.n_L + 1)
    d["LM_x"], d["LM_y"], d["LM_z"] = d.L_x / d.n_x, d.L_y / d.n_y - 2.0 * d.e_y, z + 3.0 * d.h
    s_low, s_str = d.s_eff, d.s_E_eff.fillna(d.s_F)                                           # bottom flange: the mean of 1 / s_F over the rows of units
    p = lca.MODEL["price"]
    for lv in lca.LEVELS:
        g_c, g_t, g_b = d.t_eq * 1e-3 * lca.lc3_gwp_m3(lv), d.area_l * (1.0 - d.share_w) * lca.textile_gwp_m2(lv, warp=d.A_f, spacing=s_low) + d.area_l * d.share_w * lca.textile_gwp_m2(lv, warp=d.A_f, spacing=d.s_W) + d.area_e * lca.textile_gwp_m2(lv, warp=d.A_f, spacing=s_str), d.bolts_m2 * lca.bolt_set(lv)[0]
        c_c, c_t, c_b = d.t_eq * 1e-3 * p["lc3_concrete"][lv], d.area_l * (1.0 - d.share_w) * lca.textile_price_m2(lv, warp=d.A_f, spacing=s_low) + d.area_l * d.share_w * lca.textile_price_m2(lv, warp=d.A_f, spacing=d.s_W) + d.area_e * lca.textile_price_m2(lv, warp=d.A_f, spacing=s_str), d.bolts_m2 * lca.bolt_set(lv)[1]
        tail = "" if lv == "central" else "_" + lv
        d["gwp" + tail], d["cost" + tail] = g_c + g_t + g_b, c_c + c_t + c_b
    r = mk.case(sc.INPUTS)
    r["w_qp"] = rc_w_qp(r)
    r["sls_ok"] = r["w_qp"] <= r["L_y"] / W_LIMIT
    d["w_qp"] = deflection(d, w_table, (d.g_self + qp_load()) * (d.L_y * 1e-3)**2 / 8.0)
    d["sls_ok"] = d.w_qp <= d.L_y / W_LIMIT             # marked where it fails, not part of the equivalence (user, 2026-11-08)
    d["M_ok"], d["w_ok"], d["make"] = equivalents(d, r)
    d["serv_ok"] = np.isfinite(d.w)                   # every module below the peak of its M-k under g + q along its stretch (user, 2026-11-07)
    d["equiv"] = d.M_ok & d.make & d.serv_ok          # the size of w is information, carrying g + q is a requirement
    d["M_req"] = m_required(d, r)
    d["M_ratio"], d["w_ratio"] = d.M_R / d.M_req, d.w / w_reference(d, r)
    best = lambda x, col="gwp": x.loc[x[col].idxmin()].to_dict() if len(x) else None  # noqa: E731
    eq, near = d[d.equiv], d[d.make & d.w_ok]
    F = dict(n_designs=len(d), n_make=int(d.make.sum()), n_make_w=len(near), n_make_M=int((d.make & d.M_ok).sum()), n_equivalent=len(eq), best=best(eq), best_cost=best(eq, "cost"),
             start=best(eq) or best(d[d.make & d.M_ok]) or best(near.assign(x=-near.M_R), "x") or best(d[d.make].assign(x=-d.M_R), "x") or best(d.assign(x=-d.M_R), "x"))
    return r, F, d


def reset_inputs():
    """Back to the defaults of slab_inputs and lca_model.yaml."""
    fresh = lca.load_model()
    lca.MODEL.clear()
    lca.MODEL.update(fresh)
    sc.INPUTS.clear()
    sc.INPUTS.update(slab_inputs.DEFAULTS, lca={})
    apply_inputs({})


def set_inputs(values):
    """Exactly the inputs of a run: the defaults and lca_model.yaml, then its values."""
    fresh = lca.load_model()
    lca.MODEL.clear()
    lca.MODEL.update(fresh)
    sc.INPUTS.clear()
    sc.INPUTS.update(slab_inputs.DEFAULTS, lca={})
    apply_inputs(dict(values))


def apply_inputs(values):
    """New values of the slab, the load, the rules and the coefficients, at once, kept in input/slab_inputs.yaml."""
    sc.INPUTS.update(values)
    i = sc.INPUTS
    sc.MODULE_KG_MAX, sc.MIN_UNITS, sc.T_MIN, sc.COVER, sc.T_GRID = float(i["module_kg"]), int(i["min_units"]), float(i["t_min"]), float(i["cover"]), float(i["t_grid"])
    sc.COVER_B, sc.GAP = float(i["cover_b"]), float(i["layer_gap"])
    sc.MAX_UNITS = tuple(int(i.get(k, slab_inputs.DEFAULTS[k])) for k in ("nx_max", "ny_max"))
    sc.LM_MAX, sc.M_OVER = (float(i["lm_x"]), float(i["lm_y"]), float(i["lm_z"])), float(i["m_over"])
    sc.set_bounds(i)
    sc.set_floor(i)
    mk.configure(i)
    i["lca"] = {k: float(v) for k, v in (i.get("lca") or {}).items()}
    lca.apply_inputs(i)
    slab_inputs.save(i)
    _raw.cache_clear()
    stored.cache_clear()
    _curves.cache_clear()
    _MODS.clear()


def table(head, rows):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def pct(a, b):
    return f"{100.0 * (a / b - 1.0):+.0f} %"


def w_text(w):
    return f"{w:.1f}" if np.isfinite(w) else "above the curve"


def ratio_text(a, b):
    return f"{a / b:.2f}" if np.isfinite(a) and np.isfinite(b) else "-"


# ---------------------------------------------------------------- RC
def rc_html(c):
    l = c["lca"]
    mode = sc.INPUTS.get("rc_mode", "design")
    how = (f"{slab_inputs.RC_MODES[mode]}, EN 1992-1-1 detailing, {c['designed']} slabs checked with the M-k in order of kg CO2-eq; h, Ø and s of the form are not used"
           if c.get("designed") else ("no slab of the ranges reaches m_Ed, the strongest is shown" if c.get("designed") == 0 else "given h, Ø and s of the form"))
    return table(["Quantity", "Value"], [
        ["<b>The slab</b>", how],
        ["<b>Thickness, bars</b>", f"<b>h = {c['h']:.0f} mm, Ø{c['phi']:.0f}/{c['s']:.0f}</b>, {c['a_s'] * 1e3:.0f} mm²/m, d = {c['d']:.0f} mm"],
        ["Steel", f"{c['steel_kg_m2']:.1f} kg/m²"],
        ["Own weight + q", f"{c['g_self']:.2f} + {c['q']:g} kN/m²"],
        ["Moment under this load", f"{c['m_load']:.1f} kN m/m"],
        ["M_R,section, own weight 1.35 g L²/8", f"{c['M_R']:.1f}, {sc.m_own(c['g_self']):.1f} kN m/m"],
        ["<b>M_R,RC = M_R,section − own weight ≥ m_Ed</b>", f"<b>{c['M_R'] - sc.m_own(c['g_self']):.1f}</b> ≥ {sc.m_required():.1f} kN m/m, " + (GOOD if c['M_R'] - sc.m_own(c['g_self']) >= sc.m_required() - 1e-9 else BAD)],
        ["m_Rd, EN 1992-1-1 design values, against m_Ed + own weight", f"{c['m_Rd']:.1f} kN m/m, used to {(sc.m_required() + sc.m_own(c['g_self'])) / c['m_Rd']:.2f}"],
        ["<b>w</b>", f"<b>{w_text(c['w'])} mm</b>, L/{sc.L / c['w']:.0f}, L/250 = {sc.L / 250.0:.0f} mm " + (GOOD if c['w'] <= sc.L / 250.0 else BAD)],
        ["<b>kg CO2-eq per m² of slab</b>", f"<b>{l['central']['gwp']:.0f}</b>"],
        ["<b>EUR per m² of slab</b>", f"<b>{l['central']['cost']:.0f}</b>"]])


# ---------------------------------------------------------------- design moment
def _use():
    """The use, g_2 and q_k when q is the sum of its preset, else None for both."""
    use = sc.INPUTS.get("use", "residential")
    g2, qk = slab_inputs.USES.get(use, (None, None))
    return (use, g2, qk) if g2 is not None and abs(g2 + qk - sc.Q * 1e3) < 1e-9 else (use, None, None)


def actions_html(i=None):
    """The assumptions of the design moment and its values for the RC slab and the selected waterbomb."""
    r, x = stored()[0], _selected(i)
    use, g2, qk = _use()
    q = sc.Q * 1e3
    loads = f"{g2:g} + {qk:g} = {q:g} kN/m², " + ("finishes + EN 1991-1-1 Table 6.2, category A" if use == "residential" else "insulation, assumed + EN 1991-1-1 Table 6.10, category H") if g2 is not None else f"{q:g} kN/m², given"
    rules = table(["Assumption", ""], [
        ["System", "one-way slab, simply supported on two lines, span L_y, per metre of width"],
        ["Use, g_2 + q_k", f"{use}, {loads}"],
        ["Own weight g_1", "RC 25 kN/m³ · h, waterbomb 24 kN/m³ · t_eq"],
        ["ULS, EN 1990 eq. 6.10", "q_d = 1.35 g_1 + 1.5 (g_2 + q_k), g_2 with 1.5 on the safe side"],
        ["m_Ed", "1.5 (g_2 + q_k) L_y² / 8 at mid-span, the applied loads, one value for both slabs"],
        ["M_R", "M_R,section − 1.35 g_1 L_y² / 8, the own weight included, M_R ≥ m_Ed"],
        ["Load of w", "g_1 + g_2 + q_k, characteristic"]])
    one = lambda g, L, M_sec: [f"{L:.0f}", f"<b>{sc.m_required(L):.1f}</b>", f"{g:.2f}", f"{sc.m_own(g, L):.1f}", f"{M_sec:.1f}", f"<b>{M_sec - sc.m_own(g, L):.1f}</b>"]  # noqa: E731
    head = ["L_y [mm]", "<b>m_Ed [kN m/m]</b>", "g_1 [kN/m²]", "own weight 1.35 g_1 L_y²/8 [kN m/m]", "M_R,section [kN m/m]", "<b>M_R [kN m/m]</b>"]
    cols = [one(r["g_self"], sc.L, r["M_R"])] + ([one(x["g_self"], x["L_y"], x["M_R"] + sc.m_own(x["g_self"], x["L_y"]))] if x is not None else [])
    return rules + table(["", "RC slab"] + (["WB, selected"] if x is not None else []), [[h] + [c[k] for c in cols] for k, h in enumerate(head)])


_MODS = {}


def _mods_of(x):
    """s_F [mm], M_R,section [kN m/m] and extra layers of every module i = 0 ... 2n along the span of a design (slab_capacity.module_positions); a design stored
    before the modules had their own s_F is evaluated once with the M-k, so that the plot is that of the selected design."""
    n = int(x["n_y"])
    sm, mm, nm = x.get("s_mods"), x.get("M_mods"), x.get("n_mods")
    if isinstance(sm, str) and isinstance(mm, str) and isinstance(nm, str) and float(x.get("tuned", 0) or 0) >= 6:
        return [float(v) for v in sm.split(";")], [float(v) for v in mm.split(";")], [int(v) for v in nm.split(";")]
    key = sc._key(x)
    if key not in _MODS:
        q = sc.evaluate(dict(x, tuned=6))
        _MODS[key] = (([float(v) for v in q["s_mods"].split(";")], [float(v) for v in q["M_mods"].split(";")], [int(v) for v in q["n_mods"].split(";")]) if q.get("status") == "ok"
                      else ([float(x["s_F"])] * (2 * n + 1), [float(x["M_R"]) + sc.m_own(float(x["g_self"]), float(x["L_y"]))] * (2 * n + 1), [int(x["n_E"])] * (2 * n + 1)))
    return _MODS[key]


def _rows_of(x):
    """s_F [mm] and M_R,section [kN m/m] of the full module of each row of units along the span."""
    s_m, M_m, _ = _mods_of(x)
    n = int(x["n_y"])
    return [s_m[2 * j + 1] for j in range(n)], [M_m[2 * j + 1] for j in range(n)]


def span(i=None):
    """One m_Ed along the span, of the applied loads with 1.5 [kN m/m], and the M_R of both slabs with their own weight included,
    M_R = M_R,section - 1.35 g L^2 / 8: one value for the RC slab, one per module of the selected waterbomb, each with its own s_F, from its
    mid-span cut (the full module in the middle of each unit, the half modules on the unit boundaries), held over its stretch of the span."""
    r, x = stored()[0], _selected(i)
    q = sc.Q * 1e3
    out = dict(rc=dict(L=sc.L * 1e-3, m_Ed=sc.m_required(sc.L), M_sec=r["M_R"], m_own=sc.m_own(r["g_self"], sc.L), M_R=r["M_R"] - sc.m_own(r["g_self"], sc.L),
                       q_d=1.35 * r["g_self"] + 1.5 * q, q_a=1.5 * q), wb=None)
    if x is not None:
        n = int(x["n_y"])
        s_m, M_m, n_m = _mods_of(x)
        ly = x["L_y"] * 1e-3
        me, mo = sc.m_required(x["L_y"]), sc.m_own(x["g_self"], x["L_y"])
        mods = []
        needs = sc.module_needs(n, x["L_y"], x["g_self"])                    # the largest m_Ed over the stretch of each module, the ULS of the search
        for k, (y, full, _) in enumerate(sc.module_positions(n, ly)):
            mods.append(dict(y0=max(0.0, y - ly / (4.0 * n)), y1=min(ly, y + ly / (4.0 * n)), y=y, M_R=M_m[k] - mo, need=needs[k][1], s=s_m[k], n_E=n_m[k],
                             kind="full" if full else "half", j=k))
        rows = [dict(y0=j * ly / n, y1=(j + 1) * ly / n, s=s_m[2 * j + 1], M_R=mods[2 * j + 1]["M_R"], need=mods[2 * j + 1]["need"]) for j in range(n)]
        out["wb"] = dict(L=ly, m_Ed=me, m_own=mo, M_R=float(x["M_R"]), q_d=1.35 * x["g_self"] + 1.5 * q, rows=rows, mods=mods)
    return out


# ---------------------------------------------------------------- search
def search_inputs():
    names = dict(L_x="L_x, assembly", L_y="L_y, assembly and span", L_z="L_z", h="h", e_h="h_e, thickening of the strip 2 e_x", e_x="e_x, gives γ", n_x="n_x", n_y="n_y", n_L="n_L",
                 n_E="n_E, only in the strip 2 e_x", A_f="A_f, warp roving area / 1.85 mm²", s_W="s_W, spacing of the full layer in the webs and top flanges [mm]")
    return table(["Variable", "Range"], [[names[k], f"{v0:g} to {v0 + dv * n:g}, step {dv:g}"] for k, v0, dv, n in sc.SEARCH_VARIABLES]
                 + [["s_F", f"one grid per module for the bottom flange and the extra layers of its strip 2 e_x, {sc.S_MIN:g} to {sc.S_MAX:g} mm in steps of {sc.S_ROUND:g} mm, with the fewest extra layers: m_Ed ≤ M_R ≤ {1.0 + sc.M_OVER:.2f} m_Ed at every module"], ["n_L", "1, one full layer"], ["h", "h_min, a deeper module rather than a thicker plate"], ["e_y", "the least from max(20 mm, 2h) on 5 mm that meets b/a ≤ 5"], ["Objectives", "least kg CO2-eq/m², least w / L_y"], ["Constraints", f"m_Ed ≤ M_R ≤ {1.0 + sc.M_OVER:.2f} m_Ed, manufacturing rules"]])


def stale():
    """Why the stored designs are not those of the inputs, empty when they are: the waterbomb material of the last search against the inputs."""
    i = search_info()
    mat = (i or {}).get("material")
    if mat and any(abs(float(mat.get(k, v)) - float(v)) > 1e-9 for k, v in sc.wb_material().items() if isinstance(v, (int, float))):
        return "The waterbomb material changed since the last search: run the optimisation again."
    done = {tuple(p) for p in (i or {}).get("grids", [])}
    if i and i.get("method") == "guided" and done and not {tuple(p) for p in sc.unit_counts()} <= done:
        return "The largest grid n_x, n_y covers grids that the last search did not: run the optimisation again."
    return ""


def search_info():
    path = sc.family_path()[:-4] + "_search.json"
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _hms(t):
    t = int(t)
    return f"{t // 3600}h{t % 3600 // 60:02d}m{t % 60:02d}s"


def funnel():
    _, F, _ = stored()
    i = search_info()
    head = []
    if i and i.get("method") == "guided":
        head = [[f"Last search, guided, {i['pairs']} unit counts, {_hms(i['seconds'])}", f"{i['n_mk']:,} new M-k"]] + [
            [f"best of {b['n_x']} x {b['n_y']}: L_z {b['L_z']:g}, h {b['h']:g}, e_x {b['e_x']:g}, n_E {b['n_E']}, A_f {b['A_f']:g}", f"{b['gwp']:.1f} kg CO2-eq/m²"] for b in i.get("best", [])]
    elif i and i.get("method") in ("ga", "sa"):
        budget = f"{i['generations']} x {i['pop']}" if i["method"] == "ga" else f"{i['steps']} steps x {i['chains']} chains"
        head = [[f"Last search, {i['method'].upper()}, {budget}, seed {i['seed']}, {_hms(i['seconds'])}", f"{i['n_mk']:,} new M-k"]] + [
            [f"best of {b['n_x']} x {b['n_y']}: L_z {b['L_z']:g}, h {b['h']:g}, e_x {b['e_x']:g}, n_E {b['n_E']}, A_f {b['A_f']:g}", f"{b['gwp']:.1f} kg CO2-eq/m²"] for b in i.get("best", [])[:5]]
    elif i:
        head = [[f"Last search, NSGA-II, {i['generations']} x {i['pop']}, seed {i['seed']}, {_hms(i['seconds'])}", f"{i['n_mk']:,} new M-k"]]
    return table(["Step", "Designs"], head + [
        ["Evaluated with the M-k on this floor", f"<b>{F['n_designs']:,}</b>"],
        ["Manufacturing rules", f"{F['n_make']:,}"],
        ["and w ≤ w_RC", f"{F['n_make_w']:,}"],
        ["and M_R ≥ M_R,req, instead of w", f"{F['n_make_M']:,}"],
        ["<b>Equivalents, all of these</b>", f"<b>{F['n_equivalent']:,}</b>"]])


# ---------------------------------------------------------------- one design
CURVE_KEYS = ("a", "b", "c", "e_x", "e_y", "gamma", "h", "L_z", "n_L", "n_E", "A_f", "s_F", "s_W", "s_E", "e_h")   # L_z gives h_t (facet_thickening)


def curves(x):
    """Section and M-k of a stored design: the mid-span cut of the module at mid-span i = n, with its own grid and extra layers (tune_module)."""
    n = int(x["n_y"])
    s_m, _, n_m = _mods_of(dict(x))
    return _curves(tuple(float(x[k]) for k in CURVE_KEYS), float(s_m[n]), int(n_m[n]), n % 2 == 1)


@functools.lru_cache(maxsize=32)
def _curves(key, s, k, full):
    r = dict(zip(CURVE_KEYS, key))
    r = dict(r, n_L=int(r["n_L"]), n_E=int(r["n_E"]))
    sec, m = sc.module_section(r, full, k)              # its own layers on its own thickening
    sec = sc.with_spacing(sec, r, s, s_e=s)
    return sec, sec.moment_curvature(m, n_k=100)


def _lookup(v):
    _, _, d = stored()
    k = pd.Series(True, index=d.index)
    for name in KEYS:
        k &= np.isclose(d[name], v[name])
    return d[k].iloc[0] if k.any() else None


def why_not(v):
    """Why a combination is not in the stored family."""
    ey = max(20.0, 2.0 * v["h"], float(v.get("e_y") or 0.0))
    try:
        d = af.solve_closed_form((v.get("L_x", sc.LX), v.get("L_y", sc.L), v["L_z"]), v["gamma"], ey, v["h"], int(v["n_x"]), int(v["n_y"]))
    except ValueError as e:
        return f"finder limits: {e}"
    if d.violations(e_min=20.0):
        return f"finder limits: {d.violations(e_min=20.0)[0]}"
    if not 0.5 <= d.b / d.a <= 5.0:
        return f"shape: b/a = {d.b / d.a:.2f}, allowed 0.5 to 5"
    if d.gamma < 0.1:
        return f"shape: γ = {d.gamma:.2f} is below 0.1"
    if v.get("n_E") and v["n_L"] != 1:
        return "layers: extra layers in the strip go with one full layer"
    return "search: it did not propose this design"


# ---------------------------------------------------------------- comparison and coefficients
def _selected(i=None):
    _, F, d = stored()
    if i is None:
        return F["start"]
    if not 0 <= int(i) < len(d):
        raise IndexError(f"design {int(i)} is not stored: the designs changed since the page was loaded, {len(d)} are stored now; run the cell of the page again")
    return d.iloc[int(i)].to_dict()


def material_rows(i=None):
    """kg CO2-eq per m2 of floor as amount of each material per m2 times its coefficient, A1-A3, central values: rows (system, material, amount, unit, coefficient, unit, product)."""
    r, x = stored()[0], _selected(i)
    g, f = lca.MODEL["gwp"], lca.MODEL["fasteners"]
    rows = [("RC", "concrete C30/37", r["h"] * 1e-3, "m³/m²", g["rc_concrete_C30_37"]["central"], "per m³"),
            ("RC", "rebar B500", r["steel_kg_m2"], "kg/m²", g["rebar_B500"]["central"], "per kg")]
    if x is not None:
        parts = ((x["area_l"] * (1.0 - x["share_w"]), x["s_eff"]), (x["area_l"] * x["share_w"], x["s_W"]), (x["area_e"], x["s_E_eff"] if np.isfinite(x.get("s_E_eff", np.nan)) else x["s_E"]))
        fibre = sum(a * lca.textile_masses(warp=x["A_f"], spacing=s)[0] for a, s in parts)
        resin = sum(a * lca.textile_masses(warp=x["A_f"], spacing=s)[1] for a, s in parts)
        steel = x["bolts_m2"] * (f["bolt_kg"] + f["nut_kg"] + f["washers_kg"])
        rows += [("WB", "LC3 concrete", x["t_eq"] * 1e-3, "m³/m²", lca.lc3_gwp_m3(), "per m³"), ("WB", "carbon fibre", fibre, "kg/m²", g["carbon_fibre"]["central"], "per kg"),
                 ("WB", "epoxy resin", resin, "kg/m²", g["epoxy_resin"]["central"], "per kg"), ("WB", "bolts, nuts, washers", steel, "kg/m²", g["fasteners_steel"]["central"], "per kg"),
                 ("WB", "rubber inlays", x["bolts_m2"] * f["inlay_kg"], "kg/m²", g["rubber_inlay"]["central"], "per kg")]
    return [(a, b, c, d, e, u, c * e) for a, b, c, d, e, u in rows]


def material_html(i=None):
    rows = material_rows(i)
    body = [[sy, m, f"{a:.4g} {u}", f"{k:g} kg CO2-eq {ku}", f"<b>{p:.1f}</b>"] for sy, m, a, u, k, ku, p in rows]
    tot = {sy: sum(p for s_, *_, p in rows if s_ == sy) for sy in ("RC", "WB")}
    body += [[f"<b>{sy}, sum</b>", "", "", "", f"<b>{v:.1f}</b>"] for sy, v in tot.items() if v]
    return "<h3>kg CO2-eq per m² = amount × coefficient, A1-A3</h3>" + table(["", "Material", "Amount per m² of floor", "GWP coefficient", "kg CO2-eq/m²"], body)


def comparison_html(i=None):
    r, x = stored()[0], _selected(i)
    l = r["lca"]
    gr, cr, mr = l["central"]["gwp"], l["central"]["cost"], r["mass_kg_m2"]
    rows = [["<b>M_R, own weight included [kN m/m]</b>", f"<b>{r['M_R'] - sc.m_own(r['g_self']):.1f}</b>"], ["m_Ed [kN m/m]", f"{sc.m_required():.1f}"], ["<b>M_R / m_Ed</b>", f"{(r['M_R'] - sc.m_own(r['g_self'])) / sc.m_required():.2f}"], ["<b>w [mm]</b>", f"<b>{w_text(r['w'])}</b>"], ["<b>w / w_RC</b>", "1.00"],
            ["<b>kg CO2-eq per m² of slab</b>", f"<b>{gr:.0f}</b>"], ["<b>EUR per m² of slab</b>", f"<b>{cr:.0f}</b>"],
            ["Depth [mm]", f"{r['h']:.0f}"], ["Mass [kg/m²]", f"{mr:.0f}"], ["Moment under own weight + q [kN m/m]", f"{r['m_load']:.1f}"]]
    if x is None:
        return table(["", "RC slab"], rows)
    depth, mass = x["L_z"] + 2.0 * x["h"], x["t_eq"] * 2.4
    wb = [f"<b>{x['M_R']:.1f}</b>", f"{x['M_req']:.1f}", f"<b>{x['M_ratio']:.2f}</b>", f"<b>{w_text(x['w'])}</b>", f"<b>{ratio_text(x['w'], r['w'])}</b>",
          f"<b>{x['gwp']:.0f}</b>, {pct(x['gwp'], gr)}", f"<b>{x['cost']:.0f}</b>, {pct(x['cost'], cr)}",
          f"{depth:.0f}, {pct(depth, r['h'])}", f"{mass:.0f}, {pct(mass, mr)}", f"{x['m_load']:.1f}"]
    tail = ["<b>Equivalent</b>", "", GOOD if x["equiv"] else BAD]
    return table(["", "RC slab", "WB, selected"], [a + [b] for a, b in zip(rows, wb)] + [tail])


def bars(i=None):
    """The stacked parts and the bands of the comparison, per system."""
    l = stored()[0]["lca"]
    one = lambda kind: dict(parts=dict(concrete=l["central"][f"{kind}_concrete"], rebar=l["central"][f"{kind}_steel"]), central=l["central"][kind], low=l["low"][kind], high=l["high"][kind])  # noqa: E731
    out = [dict(name="RC", gwp=one("gwp"), cost=one("cost"))]
    x = _selected(i)
    if x is not None:
        p = lca.wb_per_m2(x["t_eq"], x["area_l"] * (1.0 - x["share_w"]), 1, x["bolts_m2"], **sc.lca_terms(x, x["area_l"], x["area_e"], x["share_w"], x["s_eff"], x["s_E_eff"] if np.isfinite(x.get("s_E_eff", np.nan)) else None))
        two = lambda kind: dict(parts=dict(concrete=p[f"{kind}_concrete"], textile=p[f"{kind}_textile"], bolts=p[f"{kind}_bolts"]), central=x[kind], low=x[f"{kind}_low"], high=x[f"{kind}_high"])  # noqa: E731
        out.append(dict(name="selected", gwp=two("gwp"), cost=two("cost")))
    return out


def t_cast_table():
    return table(["n_L", *[f"{k}" for k in range(1, 9)]], [["t_cast [mm]", *[f"{sc.t_cast_min(k):.1f}" for k in range(1, 9)]]])


def coefficients():
    p = lca.MODEL["price"]
    return table(["Per unit", "kg CO2-eq", "EUR"], [["LC3 concrete, per m³", f"{lca.lc3_gwp_m3():.0f}", f"{p['lc3_concrete']['central']:g}"],
                                                   ["Textile, per m² of layer on the 12.7 mm grid", f"{lca.textile_gwp_m2():.2f}", f"{lca.textile_price_m2():.2f}"],
                                                   ["Bolt set", f"{lca.bolt_set()[0]:.3f}", f"{lca.bolt_set()[1]:.2f}"]])
