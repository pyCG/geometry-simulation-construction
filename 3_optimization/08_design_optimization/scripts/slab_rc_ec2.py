"""slab_rc_ec2 - the RC reference slab designed to EN 1992-1-1 with the German National Annex (DIN EN 1992-1-1/NA), ULS and SLS, with its detailing.

    One-way solid slab, simply supported on two walls, span l_eff = L_y, width L_x, two free edges; per metre of width b = 1000 mm.
    Loads EN 1991-1-1 category A: g_k = 25 h + g_2, q_k; ULS EN 1990 6.10, SLS characteristic 6.14b and quasi-permanent 6.16b (psi_2 = 0.3).

    design(i)  least kg CO2-eq slab (h, bottom bars) that passes every required check; the transverse, top and edge bars follow from the rules
    checks(...)  every check with its value, its limit, its clause and whether it is required or only reported

    python scripts/slab_rc_ec2.py     writes output/Slab_Comparison/rc_slab_ec2.json and prints the checks
Units N and mm, moments N mm per mm of width, unless a name says otherwise.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "09_life_cycle_assessment", "scripts"))            # slab_lca, stage 09
import slab_inputs  # noqa: E402
import slab_lca  # noqa: E402

OUT = os.path.join(HERE, "..", "output", "Slab_Comparison", "rc_slab_ec2.json")
B = 1000.0                                  # strip width [mm]
GAMMA_RC = 25.0e-6                          # EN 1991-1-1 Table A.1, reinforced concrete [N/mm3]
RHO_S, E_S = 7850e-9, 200000.0
GAMMA_C, GAMMA_S, ALPHA_CC = 1.5, 1.15, 0.85          # 2.4.2.4 and 3.1.6(1) with the DE NA
G_G, G_Q, PSI2 = 1.35, 1.5, 0.3                       # EN 1990 Table A1.2(B), Table A1.1 category A
EPS_CU, LAMBDA, ETA = 3.5e-3, 0.8, 1.0                # 3.1.7(3), f_ck <= 50
EXPOSURE, C_MIN_DUR, DC_DEV = "XC1", 10.0, 10.0       # 4.4.1.2 Table 4.4DE, 4.4.1.3 DE NA
W_MAX = 0.4                                           # 7.3.1 Table 7.1DE, XC1, quasi-permanent [mm]
D_G = 16.0                                            # largest aggregate [mm], assumed
FIRE = {"R30": (60.0, 10.0), "R60": (80.0, 20.0), "R90": (100.0, 30.0), "R120": (120.0, 40.0)}   # EN 1992-1-2 Table 5.8, one-way: h_s, a [mm]
FIRE_CLASS = "R60"                                    # floors of a residential building of class 4 (MBO), assumed
WALL = 200.0                                          # wall thickness at the supports [mm], assumed
RH, T0 = 50.0, 28.0                                   # indoor relative humidity [%], age at loading [d], assumed
BETA1, TOP_LENGTH = 0.25, 0.2                         # 9.3.1.2(2) with 9.2.1.2(1) DE NA: top bars at the end supports, share of the span moment and of the span
EXTRAS = 1.03                                         # spacers, chairs and tie wire, share of the bar mass, assumed
H_RANGE = tuple(float(v) for v in range(80, 321, 10))
PHIS = (8.0, 10.0, 12.0, 14.0, 16.0)
SPACINGS = (75.0, 100.0, 125.0, 150.0, 175.0, 200.0, 250.0)
MESH = tuple((p, s) for p in (6.0, 8.0, 10.0, 12.0) for s in (100.0, 125.0, 150.0, 200.0, 250.0))   # bars of the transverse, top and edge layers


def area(phi, s):
    """Bar area per mm of width [mm2/mm]."""
    return math.pi * phi**2 / 4.0 / s


def material(f_ck, f_yk):
    """C f_ck and B f_yk: Table 3.1 formulas, design values with the DE NA."""
    f_cm = f_ck + 8.0
    f_ctm = 0.3 * f_ck**(2.0 / 3.0) if f_ck <= 50.0 else 2.12 * math.log(1.0 + f_cm / 10.0)
    return dict(f_ck=f_ck, f_cm=f_cm, f_ctm=f_ctm, f_ctk=0.7 * f_ctm, E_cm=22000.0 * (f_cm / 10.0)**0.3, f_cd=ALPHA_CC * f_ck / GAMMA_C,
                f_yk=f_yk, f_yd=f_yk / GAMMA_S, eps_yd=f_yk / GAMMA_S / E_S)


def loads(i, h):
    """Characteristic and combined loads per m2 [kN/m2]: g_2 finishes and q_k from the use, own weight 25 h."""
    g2, qk = slab_inputs.USES.get(i.get("use", "residential"), (0.0, float(i["q"])))
    g2 = float(i["q"]) - qk
    g1 = GAMMA_RC * h * 1e3
    gk = g1 + g2
    return dict(g1=g1, g2=g2, gk=gk, qk=qk, p_d=G_G * gk + G_Q * qk, p_k=gk + qk, p_qp=gk + PSI2 * qk)


def creep_shrinkage(m, h):
    """phi(inf, t0) and eps_cs(inf) after Annex B and 3.1.4, cement class N, h_0 = 2 A_c / u = h (both faces dry)."""
    h0, f_cm = h, m["f_cm"]
    a1, a2 = (min(1.0, (35.0 / f_cm)**0.7), min(1.0, (35.0 / f_cm)**0.2))
    phi_rh = (1.0 + (1.0 - RH / 100.0) / (0.1 * h0**(1.0 / 3.0)) * a1) * a2
    phi = phi_rh * 16.8 / math.sqrt(f_cm) / (0.1 + T0**0.2)
    eps_cd0 = 0.85 * (220.0 + 110.0 * 4.0) * math.exp(-0.12 * f_cm / 10.0) * 1e-6 * 1.55 * (1.0 - (RH / 100.0)**3)
    k_h = float(np.interp(h0, (100.0, 200.0, 300.0, 500.0), (1.0, 0.85, 0.75, 0.70)))
    eps_ca = 2.5 * (m["f_ck"] - 10.0) * 1e-6
    return dict(phi=phi, eps_cd=k_h * eps_cd0, eps_ca=eps_ca, eps_cs=k_h * eps_cd0 + eps_ca, h0=h0)


def cover(phi, fire=FIRE_CLASS):
    """c_nom of the bottom bars: c_min = max(c_min,b = phi, c_min,dur, 10) + Delta c_dev (4.4.1), raised so that the axis distance a = c + phi/2 meets the fire class; 5 mm steps."""
    c = max(phi, C_MIN_DUR, 10.0) + DC_DEV
    c = max(c, FIRE[fire][1] - phi / 2.0)
    return 5.0 * math.ceil(c / 5.0 - 1e-9)


def _cracked(a_s, d, alpha):
    """Neutral axis depth and second moment of the cracked section, concrete in compression only, steel transformed with alpha."""
    r = alpha * a_s / (B * d) * B
    x = r * d * (-1.0 + math.sqrt(1.0 + 2.0 / r)) if r > 0 else 0.0
    return x, B * x**3 / 3.0 + alpha * a_s * B * (d - x)**2


def _uncracked(a_s, d, h, alpha):
    a = B * h + (alpha - 1.0) * a_s * B
    x = (B * h**2 / 2.0 + (alpha - 1.0) * a_s * B * d) / a
    return x, B * h**3 / 12.0 + B * h * (h / 2.0 - x)**2 + (alpha - 1.0) * a_s * B * (d - x)**2


def deflection(m, a_s, d, h, L, p, cs, long_term=True, n=201):
    """Mid-span deflection by integrating the curvature, 7.4.3: kappa = zeta kappa_II + (1 - zeta) kappa_I, zeta = 1 - beta (M_cr / M)^2,
    beta 0.5 sustained, E_c,eff = E_cm / (1 + phi), shrinkage curvature eps_cs alpha_e S / I (7.21). p in kN/m2 [mm]."""
    e_c = m["E_cm"] / (1.0 + cs["phi"]) if long_term else m["E_cm"]
    alpha = E_S / e_c
    beta, eps = (0.5, cs["eps_cs"]) if long_term else (1.0, 0.0)
    x1, i1 = _uncracked(a_s, d, h, alpha)
    x2, i2 = _cracked(a_s, d, alpha)
    s1, s2 = a_s * B * (d - x1), a_s * B * (d - x2)
    m_cr = m["f_ctm"] * B * h**2 / 6.0
    y = np.linspace(0.0, L, n)
    M = p * 1e-3 * B * y * (L - y) / 2.0
    k1 = M / (e_c * i1) + eps * alpha * s1 / i1
    k2 = M / (e_c * i2) + eps * alpha * s2 / i2
    zeta = np.where(M > m_cr, 1.0 - beta * (m_cr / np.maximum(M, 1e-9))**2, 0.0)
    kap = zeta * k2 + (1.0 - zeta) * k1
    unit = np.minimum(y, L - y) / 2.0                     # moment of a unit force at mid-span
    return float(np.trapezoid(kap * unit, y))


def mesh_for(a_req, s_max):
    """The lightest bars of MESH with a >= a_req and s <= s_max."""
    ok = [(area(p, s), p, s) for p, s in MESH if area(p, s) >= a_req - 1e-12 and s <= s_max]
    return min(ok)[1:] if ok else (MESH[-1][0], min(s for _, s in MESH))


SLS_CHECKS = ("sigma_s", "sigma_c_qp", "as_min_crack", "crack", "deflection")


def checks(i, h, phi, s, fire=FIRE_CLASS, sls=True):
    """Every check of the slab h with bottom bars phi / s. Each entry: (value, limit, clause, required, ok, unit, text).
    sls=False keeps the SLS checks as reported only, the slab designed for the ULS and the detailing alone."""
    L, Lx = float(i["L_y"]), float(i["L_x"])
    m = material(float(i["f_ck"]), float(i["f_yk"]))
    ld = loads(i, h)
    c = cover(phi, fire)
    d = h - c - phi / 2.0
    a_s = area(phi, s)
    cs = creep_shrinkage(m, h)
    a_sup = min(h / 2.0, WALL / 2.0)                      # 5.3.2.2: support line to support face
    out = {}

    def put(k, v, lim, clause, req, ok, unit, text):
        out[k] = dict(value=float(v), limit=float(lim), clause=clause, required=bool(req), ok=bool(ok), unit=unit, text=text)

    # ULS bending, rectangular stress block
    m_ed = ld["p_d"] * 1e-3 * L**2 / 8.0
    x = a_s * m["f_yd"] / (LAMBDA * ETA * m["f_cd"])
    m_rd = a_s * m["f_yd"] * (d - LAMBDA * x / 2.0)
    eps_s = EPS_CU * (d - x) / x
    put("bending", m_ed * 1e-3, m_rd * 1e-3, "6.1, 3.1.7(3)", True, m_ed <= m_rd, "kN m/m", "m_Ed <= m_Rd")
    put("ductility", x / d, 0.45, "5.4(2) DE NA", True, x / d <= 0.45 and eps_s >= m["eps_yd"], "-", "x/d <= 0.45, steel yields")
    # reinforcement limits and spacing
    a_min = max(0.26 * m["f_ctm"] / m["f_yk"], 0.0013) * d
    a_rob = m["f_ctm"] * h**2 / 6.0 / (m["f_yk"] * 0.9 * d)
    put("as_min", a_s * 1e3, max(a_min, a_rob) * 1e3, "9.3.1.1(1), 9.2.1.1(1) DE NA", True, a_s >= max(a_min, a_rob), "mm2/m", "A_s >= A_s,min (ductility, robustness)")
    put("as_max", a_s * 1e3, 0.04 * h * 1e3, "9.2.1.1(3)", True, a_s <= 0.04 * h, "mm2/m", "A_s <= 0.04 A_c")
    s_max = float(np.interp(h, (150.0, 250.0), (150.0, 250.0)))
    put("s_max", s, s_max, "9.3.1.1(3) DE NA", True, s <= s_max, "mm", "bar spacing <= s_max,slabs")
    s_clear = max(phi, D_G + 5.0, 20.0)
    put("s_min", s - phi, s_clear, "8.2(2)", True, s - phi >= s_clear, "mm", "clear spacing >= max(phi, d_g + 5, 20)")
    put("h_min", h, 70.0, "9.3.1.1 NCI DE NA", True, h >= 70.0, "mm", "h >= 70 mm")
    # transverse, top and edge bars
    phi_t, s_t = mesh_for(0.2 * a_s, 250.0)
    put("transverse", area(phi_t, s_t) * 1e3, 0.2 * a_s * 1e3, "9.3.1.1(2) DE NA", True, area(phi_t, s_t) >= 0.2 * a_s, "mm2/m", f"transverse phi {phi_t:g}/{s_t:g} >= 20 % A_s")
    a_top = BETA1 * m_ed / (m["f_yd"] * 0.9 * d)
    phi_top, s_top = mesh_for(max(a_top, 0.0), min(s_max, 250.0))
    put("top", area(phi_top, s_top) * 1e3, a_top * 1e3, "9.3.1.2(2), 9.2.1.2(1) DE NA", True, area(phi_top, s_top) >= a_top, "mm2/m", f"top bars phi {phi_top:g}/{s_top:g} for 25 % of m_Ed over 0.2 l")
    # shear without shear reinforcement at d from the support face
    v_ed = ld["p_d"] * 1e-3 * (L / 2.0 - a_sup - d)
    k = min(1.0 + math.sqrt(200.0 / d), 2.0)
    rho = min(a_s / d, 0.02)
    v_rdc = max(0.15 / GAMMA_C * k * (100.0 * rho * m["f_ck"])**(1.0 / 3.0), 0.0525 / GAMMA_C * k**1.5 * math.sqrt(m["f_ck"])) * d
    put("shear", v_ed, v_rdc, "6.2.2(1) DE NA", True, v_ed <= v_rdc, "kN/m", "V_Ed <= V_Rd,c")
    # anchorage at the end supports, all bottom bars run through, F_E = V_Ed a_l / z, a_l = d (9.2.1.3(2), 9.3.1.2)
    v0 = ld["p_d"] * 1e-3 * L / 2.0
    f_e = v0 * d / (0.9 * d)
    f_bd = 2.25 * 1.0 * 1.0 * 1.0 * m["f_ctk"] / GAMMA_C
    l_brqd = phi / 4.0 * (f_e / a_s) / f_bd
    l_dir = max(2.0 / 3.0 * l_brqd, 6.7 * phi)
    l_av = WALL - c
    put("anchorage", l_dir, l_av, "8.4.4, 9.2.1.4(3) DE NA", True, l_dir <= l_av, "mm", "l_bd,dir <= wall - c_nom")
    # SLS stresses, cracked elastic section; alpha_e = 15 for the long-term stresses (7.2 DE NA)
    m_k, m_qp = ld["p_k"] * 1e-3 * L**2 / 8.0, ld["p_qp"] * 1e-3 * L**2 / 8.0
    x15, i15 = _cracked(a_s, d, 15.0)
    sig_s_k = 15.0 * m_k * B * (d - x15) / i15
    sig_c_qp = m_qp * B * x15 / i15
    sig_c_k = m_k * B * x15 / i15
    put("sigma_s", sig_s_k, 0.8 * m["f_yk"], "7.2(5)", True, sig_s_k <= 0.8 * m["f_yk"], "MPa", "sigma_s (characteristic) <= 0.8 f_yk")
    put("sigma_c_qp", sig_c_qp, 0.45 * m["f_ck"], "7.2(3)", True, sig_c_qp <= 0.45 * m["f_ck"], "MPa", "sigma_c (quasi-permanent) <= 0.45 f_ck, linear creep")
    put("sigma_c_k", sig_c_k, 0.6 * m["f_ck"], "7.2(2)", False, sig_c_k <= 0.6 * m["f_ck"], "MPa", "sigma_c (characteristic) <= 0.6 f_ck, for XD, XF, XS only")
    # cracking: minimum reinforcement 7.3.2 and the crack width 7.3.4 with s_r,max of the DE NA, quasi-permanent
    a_cr = 0.4 * 0.8 * m["f_ctm"] * B * h / 2.0 / m["f_yk"] / B
    put("as_min_crack", a_s * 1e3, a_cr * 1e3, "7.3.2(2)", True, a_s >= a_cr, "mm2/m", "A_s >= k_c k f_ct,eff A_ct / f_yk")
    a_e = E_S / m["E_cm"]
    x_e, i_e = _cracked(a_s, d, a_e)
    sig_s = a_e * m_qp * B * (d - x_e) / i_e
    h_ef = min(2.5 * (h - d), (h - x_e) / 3.0, h / 2.0)
    rho_eff = a_s / h_ef
    de = max((sig_s - 0.4 * m["f_ctm"] / rho_eff * (1.0 + a_e * rho_eff)) / E_S, 0.6 * sig_s / E_S)
    s_r = min(phi / (3.6 * rho_eff), sig_s * phi / (3.6 * m["f_ctm"]))
    w_k = s_r * de
    put("crack", w_k, W_MAX, "7.3.4 DE NA, Table 7.1DE", True, w_k <= W_MAX, "mm", f"w_k <= w_max ({EXPOSURE}, quasi-permanent)")
    # deflection: direct calculation with creep and shrinkage, and the slenderness of the DE NA
    w_qp = deflection(m, a_s, d, h, L, ld["p_qp"], cs)
    w_g1 = deflection(m, a_s, d, h, L, ld["g1"], cs, long_term=False)
    put("deflection", w_qp, L / 250.0, "7.4.1(4), 7.4.3", True, w_qp <= L / 250.0, "mm", "w (quasi-permanent, creep, shrinkage) <= l/250")
    put("deflection_inc", w_qp - w_g1, L / 500.0, "7.4.1(5)", False, w_qp - w_g1 <= L / 500.0, "mm", "w after the partitions <= l/500")
    put("slender", L / d, 35.0, "7.4.2 DE NA (K = 1)", False, L / d <= 35.0, "-", "l/d <= K 35")
    put("slender_part", L / d, 150.0 / (L * 1e-3), "7.4.2 DE NA (K = 1)", False, L / d <= 150.0 / (L * 1e-3), "-", "l/d <= K^2 150/l, partitions")
    # fire, tabulated data
    h_f, a_f = FIRE[fire]
    put("fire", c + phi / 2.0, a_f, f"EN 1992-1-2 Table 5.8, {fire}", True, h >= h_f and c + phi / 2.0 >= a_f, "mm", f"h >= {h_f:g}, axis distance a >= {a_f:g}")
    if not sls:
        for k in SLS_CHECKS:
            out[k]["required"] = False
    geo = dict(h=h, phi=phi, s=s, c=c, d=d, a_s=a_s, phi_t=phi_t, s_t=s_t, phi_top=phi_top, s_top=s_top, x=x, m_ed=m_ed, m_rd=m_rd, v_ed=v_ed, v_rdc=v_rdc,
               w_qp=w_qp, w_k=w_k, sig_s_qp=sig_s, a_sup=a_sup, L=L, L_x=Lx, l_dir=l_dir, cs=cs, loads=ld, mat=m, fire=fire)
    return out, geo


def bars(g):
    """The bar schedule of the whole slab L_x by l_eff: (mark, phi, spacing, number, length [mm], mass [kg]); bars from wall face to wall face plus the anchorage into the walls."""
    L, Lx, h, c = g["L"], g["L_x"], g["h"], g["c"]
    l_n = L - 2.0 * g["a_sup"]
    kg = lambda phi, n, length: n * length * math.pi * phi**2 / 4.0 * RHO_S  # noqa: E731
    rows = []
    def add(mark, phi, s, n, length, what):
        rows.append(dict(mark=mark, phi=phi, s=s, n=int(n), length=round(length), kg=kg(phi, n, length), what=what))
    n1 = math.floor((Lx - 2.0 * c) / g["s"]) + 1
    add(1, g["phi"], g["s"], n1, l_n + 2.0 * (WALL - c), "bottom, main, along the span")
    add(2, g["phi_t"], g["s_t"], math.floor(l_n / g["s_t"]) + 1, Lx - 2.0 * c, "bottom, transverse")
    l_top = TOP_LENGTH * l_n + WALL - c
    n_top = math.floor((Lx - 2.0 * c) / g["s_top"]) + 1
    add(3, g["phi_top"], g["s_top"], 2 * n_top, l_top + (h - 2.0 * c), "top, at both walls, end bent down")
    n_tt = math.floor(TOP_LENGTH * l_n / 250.0) + 1
    add(4, 6.0, 250.0, 2 * n_tt, Lx - 2.0 * c, "top, transverse over the top bars")
    s_u = 250.0
    add(5, 8.0, s_u, 2 * (math.floor(l_n / s_u) + 1), 2.0 * 2.0 * h + (h - 2.0 * c), "U-bars along both free edges, legs 2h (9.3.1.4)")
    return rows


def quantities(g):
    rows = bars(g)
    area_floor = g["L"] * g["L_x"] * 1e-6
    steel = sum(r["kg"] for r in rows) * EXTRAS / area_floor
    return rows, steel


def design(i, fire=FIRE_CLASS, sls=True):
    """The least kg CO2-eq slab over H_RANGE x PHIS x SPACINGS whose required checks all pass; GWP from h and the steel of the bar schedule."""
    best = None
    for h in H_RANGE:
        for phi in PHIS:
            for s in SPACINGS:
                out, g = checks(i, h, phi, s, fire, sls)
                if not all(v["ok"] for v in out.values() if v["required"]):
                    continue
                steel = quantities(g)[1]
                gwp = slab_lca.rc_per_m2(h, steel)["gwp"]
                if best is None or gwp < best[0] - 1e-9:
                    best = (gwp, h, phi, s)
        if best is not None and h > best[1] + 40.0:      # thicker slabs only cost more concrete
            break
    if best is None:                                   # none passes: the strongest slab of the ranges, its failing checks marked by case()
        return H_RANGE[-1], PHIS[-1], SPACINGS[0]
    return best[1:]


def case(i=None, fire=FIRE_CLASS, sls=True):
    """The designed slab: geometry, checks, bar schedule, steel and kg CO2-eq per m2."""
    i = slab_inputs.load() if i is None else i
    h, phi, s = design(i, fire, sls)
    out, g = checks(i, h, phi, s, fire, sls)
    rows, steel = quantities(g)
    lca = slab_lca.rc_per_m2(h, steel)
    return dict(h=h, phi=phi, s=s, passes=all(v["ok"] for v in out.values() if v["required"]), checks=out, geo={k: v for k, v in g.items() if k not in ("cs", "loads", "mat")}, creep=g["cs"], loads=g["loads"], material=g["mat"],
                bars=rows, steel_kg_m2=steel, gwp=lca["gwp"], cost=lca["cost"], lca=lca)


def run():
    slab_lca.apply_inputs(slab_inputs.load())
    c = case()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf8") as fh:
        json.dump(c, fh, indent=1)
    g = c["geo"]
    print(f"h {c['h']:.0f} mm, c_nom {g['c']:.0f}, d {g['d']:.0f}, bottom phi {c['phi']:.0f}/{c['s']:.0f}, transverse phi {g['phi_t']:.0f}/{g['s_t']:.0f}, "
          f"top phi {g['phi_top']:.0f}/{g['s_top']:.0f}, steel {c['steel_kg_m2']:.1f} kg/m2, {c['gwp']:.1f} kg CO2-eq/m2, {c['cost']:.0f} EUR/m2")
    for k, v in c["checks"].items():
        print(f"  {'req ' if v['required'] else 'info'} {'ok  ' if v['ok'] else 'FAIL'} {k:15s} {v['value']:9.3f} vs {v['limit']:9.3f} {v['unit']:8s} {v['clause']:30s} {v['text']}")
    for r in c["bars"]:
        print(f"  pos {r['mark']}  phi {r['phi']:4.0f} / {r['s']:4.0f}  n {r['n']:4d}  l {r['length']:5d}  {r['kg']:7.1f} kg  {r['what']}")
    return c


if __name__ == "__main__":
    run()
