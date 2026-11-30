"""slab_rc_mk - the RC slab of the comparison: one M-k curve of the tool with mean values, one-way strip per metre of width, one main bar layer.

    M_R = peak of the curve / width
    w   = beam_deflection on the same curve, simply supported, under own weight + q, unfactored

    python scripts/slab_rc_mk.py     writes output/Slab_Comparison/rc_slab.json
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slab_inputs  # noqa: E402
import slab_rc_reference as rc  # noqa: E402
import slab_section as ss  # noqa: E402

EPS_UD, WIDTH = 45e-3, 1000.0
K_END = 3.5e-3                 # concrete strain added to EPS_UD for the last curvature of the curve


def configure(i):
    """Span, load, cover and the mean values from f_ck and f_yk: f_cm = f_ck + 8, f_ctm and E_cm from f_cm, f_ym = 1.1 f_yk assumed, fracture energy 73 f_cm^0.18 N/m."""
    global L, L_X, Q, COVER, MEAN
    f = float(i["f_ck"])
    f_cm = f + 8.0
    f_ctm = round(0.3 * f**(2.0 / 3.0) if f <= 50.0 else 2.12 * math.log(1.0 + f_cm / 10.0), 1)
    rc.L = L = float(i["L_y"])
    L_X, Q, COVER = float(i["L_x"]), float(i["q"]) * 1e-3, float(i["rc_cover"])
    MEAN = dict(E_c=1e3 * round(22.0 * (f_cm / 10.0)**0.3), f_c=f_cm, f_t=f_ctm, G_F=73.0 * f_cm**0.18 * 1e-3, eps_cu=0.02, E_r=rc.E_S, f_ru=1.1 * float(i["f_yk"]), eps_ud=EPS_UD, A_warp=1.0)


configure(slab_inputs.load())


def band(h, d, phi, a_s):
    """The band s of the tension softening: the mean crack distance of a bar layer, from the cover and the bar ratio in the concrete around the bars."""
    rho = a_s / min(2.5 * (h - d), h / 2.0)
    return (3.4 * COVER + 0.425 * 0.8 * 0.5 * phi / rho) / 1.7


def curve(h, phi, s, cover=None):
    """The section and its M-k with mean values; cover c_nom of the bottom bars, by default the input rc_cover."""
    a_s = math.pi * phi**2 / 4.0 / s
    d = h - (COVER if cover is None else cover) - phi / 2.0
    sec = ss.rectangle(WIDTH, h, h - d, a_s * WIDTH, n_z=200)
    return sec, sec.moment_curvature(dict(MEAN, s=band(h, d, phi, a_s)), kappa_max=(EPS_UD + K_END) / d, n_k=150), a_s, d


H_RANGE = tuple(float(v) for v in range(100, 401, 10))          # slab thickness [mm]
PHIS = (8.0, 10.0, 12.0, 14.0, 16.0, 20.0)                        # bar diameter [mm]
S_RANGE = tuple(float(v) for v in range(75, 301, 25))             # bar spacing [mm]
_DESIGN = {}


def m_ed(h):
    """Design moment of the RC strip under its own weight 25 kN/m3 h and q, EN 1990 eq. 6.10 [N mm/mm]."""
    return (1.35 * rc.GAMMA_RC * h + 1.5 * Q) * L**2 / 8.0


def detailing(i, h, phi, s):
    """EN 1992-1-1 rules of a slab bar layer: A_s >= A_s,min (9.2.1.1), A_s <= 0.04 A_c (9.2.1.1), s <= min(3h, 400) mm (9.3.1.1)."""
    a_s = math.pi * phi**2 / 4.0 / s
    d = h - COVER - phi / 2.0
    a_min = max(0.26 * MEAN["f_t"] / float(i["f_yk"]), 0.0013) * d
    return a_s >= a_min and a_s <= 0.04 * h and s <= min(3.0 * h, 400.0)


def design(i, sls=False):
    """The RC slab of least kg CO2-eq whose M_R of the M-k reaches its own m_Ed (user, 2026-11-06), the detailing rules met; with sls also w <= L/250.
    The candidates go in order of kg CO2-eq; an estimate with the mean strengths skips those far below m_Ed before the M-k runs.
    Returns (h, phi, s, number of slabs checked with the M-k)."""
    import slab_lca
    key = (sls, L, Q, COVER, float(i["f_ck"]), float(i["f_yk"]), slab_lca.MODEL["gwp"]["rc_concrete_C30_37"]["central"], slab_lca.MODEL["gwp"]["rebar_B500"]["central"])
    if key in _DESIGN:
        return _DESIGN[key]
    cands = []
    for h in H_RANGE:
        for phi in PHIS:
            for s in S_RANGE:
                if not detailing(i, h, phi, s):
                    continue
                a_s = math.pi * phi**2 / 4.0 / s
                d = h - COVER - phi / 2.0
                f_y, f_c = MEAN["f_ru"], MEAN["f_c"]
                if a_s * f_y * (d - a_s * f_y / (2.0 * 0.85 * f_c)) < 0.9 * m_ed(h):
                    continue
                cands.append((slab_lca.rc_per_m2(h, rc.steel_per_m2(a_s))["gwp"], h, phi, s))
    n = 0
    for _, h, phi, s in sorted(cands):
        n += 1
        mk = curve(h, phi, s)[1]
        if mk["M_R"] / WIDTH >= m_ed(h) and (not sls or ss.beam_deflection(mk, (rc.GAMMA_RC * h + Q) * L**2 / 8.0 * WIDTH, L) <= L / 250.0):
            _DESIGN[key] = (h, phi, s, n)
            return _DESIGN[key]
    _DESIGN[key] = (H_RANGE[-1], PHIS[-1], S_RANGE[0], 0)          # none reaches m_Ed: the strongest of the ranges, 0 slabs that pass
    return _DESIGN[key]


def case(i=None):
    """The slab of the inputs: M_R [kN m/m], w [mm], steel, kg CO2-eq and EUR per m2. mk is the curve of the tool, not JSON.
    rc_mode design takes h, phi and s from design(), given takes them from the inputs."""
    i = slab_inputs.load() if i is None else i
    n_checked, ec2 = None, None
    if i.get("rc_mode", "ec2") == "ec2":                 # EN 1992-1-1 + DE NA, every ULS and SLS check and the bar schedule (slab_rc_ec2)
        import slab_rc_ec2
        ec2 = slab_rc_ec2.case(i)
        h, phi, s = ec2["h"], ec2["phi"], ec2["s"]
    elif i.get("rc_mode") in ("design", "design_sls"):
        h, phi, s, n_checked = design(i, i.get("rc_mode") == "design_sls")
    else:
        h, phi, s = float(i["rc_h"]), float(i["rc_phi"]), float(i["rc_s"])
    sec, mk, a_s, d = curve(h, phi, s, ec2["geo"]["c"] if ec2 else None)
    g = rc.GAMMA_RC * h
    m_load = (g + Q) * L**2 / 8.0
    f_yd, f_cd = float(i["f_yk"]) / 1.15, 0.85 * float(i["f_ck"]) / 1.5          # EN 1992-1-1 with the German NA, alpha_cc = 0.85
    m_rd = a_s * f_yd * (d - a_s * f_yd / (2.0 * f_cd))                               # rectangular stress block per mm of width [N mm/mm]
    return rc.with_lca(dict(L_x=L_X, L_y=L, h=h, phi=phi, s=s, d=d, a_s=a_s, cover=COVER, g_self=g * 1e3, q=Q * 1e3, m_load=m_load * 1e-3, M_R=mk["M_R"] / WIDTH * 1e-3, m_Rd=m_rd * 1e-3,
                            w=ss.beam_deflection(mk, m_load * WIDTH, L), steel_kg_m2=ec2["steel_kg_m2"] if ec2 else rc.steel_per_m2(a_s), mass_kg_m2=h * 2.5, mk=mk,
                            m_Ed=1.5 * Q * L**2 / 8.0 * 1e-3, m_own=1.35 * g * L**2 / 8.0 * 1e-3, M_net=mk["M_R"] / WIDTH * 1e-3 - 1.35 * g * L**2 / 8.0 * 1e-3, designed=n_checked, ec2=ec2))


def run():
    c = case()
    out = {k: v for k, v in c.items() if k not in ("mk", "ec2")}
    with open(os.path.join(rc.OUTPUT_DIR, "rc_slab.json"), "w", encoding="utf8") as fh:
        json.dump(out, fh, indent=1)
    print(f"h {c['h']:.0f}  d {c['d']:.0f}  bars {c['phi']:.0f}/{c['s']:.0f}  M_R {c['M_R']:.1f} kN m/m  w {c['w']:.1f} mm  steel {c['steel_kg_m2']:.1f} kg/m2  {c['lca']['central']['gwp']:.0f} kg CO2-eq/m2  {c['lca']['central']['cost']:.0f} EUR/m2")
    return c


if __name__ == "__main__":
    run()
