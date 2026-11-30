"""slab_inputs - the inputs of the slab comparison, kept in input/slab_inputs.yaml. Missing keys take the defaults below, keys not listed there are ignored.

The RC slab, the imposed load, the rules and the coefficients apply at once on the page. FLOOR changes the M-k curves of the waterbomb family, so a new floor needs its own search, kept on disk.
"""
import json
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "input", "slab_inputs.yaml")
FLOOR = ("L_x", "L_y")
# g_2 + q_k [kN/m2]: a residential floor, finishes 1.5 and EN 1991-1-1 Table 6.2 category A 2.0; a ceiling only, insulation 0.5 (assumed) and
# EN 1991-1-1 Table 6.10 category H, roof not accessible except for maintenance, 0.4 (recommended value)
USES = dict(residential=(1.5, 2.0), ceiling=(0.5, 0.4))
RC_MODES = dict(ec2="EN 1992-1-1 + DE NA: every ULS and SLS check, least kg CO2-eq", design="designed: least kg CO2-eq with M_R ≥ m_Ed", design_sls="designed: M_R ≥ m_Ed and w ≤ L/250", given="given h, Ø and s")
DEFAULTS = dict(
    L_x=6000.0, L_y=6000.0,  # width and span of the floor [mm], one-way along y
    rc_h=220.0, rc_phi=12.0, rc_s=150.0, rc_cover=20.0, f_ck=30.0, f_yk=500.0,   # the RC slab [mm, MPa]
    q=3.5,                   # uniform imposed load, unfactored, the same on both slabs [kN/m2], g_2 + q_k of the use
    use="residential",       # the use that fills q, USES (user, 2026-11-06)
    rc_mode="ec2",           # the RC slab: ec2, designed to EN 1992-1-1 + DE NA with all checks (user, 2026-11-09); design, least kg CO2-eq with M_R >= its own m_Ed (user, 2026-11-06), or given rc_h, rc_phi, rc_s
    t_min=7.0,               # smallest castable facet thickness [mm], assumed, the built WB2.0 has t_V = 7.3
    lm_x=3000.0, lm_y=3000.0, lm_z=500.0,     # largest module at stage TMSEB [mm], assumed, none is recorded; 3000 so that 2 units span 6 m (user, 2026-11-08)
    L_z_min=80.0, L_z_max=600.0,   # interval of the assembly depth L_z searched [mm] (user, 2026-11-06)
    h_min=15.0, h_max=50.0,        # plate thickness h [mm]: the guided search keeps h = h_min, e_h thickens the strip, h_t the facets II and V (user, 2026-11-10)
    e_h_min=0.0, e_h_max=60.0,     # interval of the thickening e_h of the strip 2 e_x that holds the extra layers [mm], assumed
    e_x_min=20.0, e_x_max=600.0,   # interval of the half width e_x of the bottom flange searched [mm] (user, 2026-11-10)
    wb_E_c=33500.0, wb_f_c=89.5, wb_f_t=4.45, wb_G_F=0.95, wb_s=40.714, wb_eps_cu=5.5,   # LC3 of the waterbomb [MPa, N/mm, mm, per mille], tension coupons
    wb_E_r=110000.0, wb_f_ru=1578.6, wb_A_warp=1.85,                                       # carbon rovings [MPa, mm2 of the 3200 tex roving]
    m_over=0.05,             # M_R of every module at most this share above its m_Ed (user, 2026-11-06: 5 %)
    module_kg=1500.0,        # a craned precast piece, assumed
    min_units=2,             # an assembly, at least 2 units each way, grids 2 x 2 to 6 x 6 (user, 2026-11-08)
    nx_max=6, ny_max=6,      # the largest grid n_x x n_y searched, the only upper bound on the grid; the search finds every grid up to it (user, 2026-11-07)
    cover=5.0,               # cover and clear distance of the layers in the thinnest facet [mm], requirement CMP-05
    cover_b=5.0,             # clear distance of the lowest textile layer to the underside [mm] (user, 2026-11-06)
    layer_gap=5.0,           # clear distance between two textile layers [mm] (user, 2026-11-06)
    t_grid=1.3,              # height of one textile grid [mm], assumed
    reinforcement="tailored",  # tailored: n_E,i and s_F,i per module along the moment diagram; uniform: one n_E and s_F for every module (user, 2026-11-13)
    strip_layers="low",      # the layers of the strip h + e_h: low = the extra layers as low as they fit beside the full layer (the rule up to 27 Nov 2026);
                             # spread = all of them on one even pitch from the cover c_b to the cover below the top (user, 2026-11-27: "the new reinforcements
                             # should cover the whole hight and be spaced there, along the hight h + h_e")
    lca={})                  # overrides of lca_model.yaml, "gwp.rebar_B500.central": value


def load():
    out = dict(DEFAULTS, lca={})
    if os.path.exists(PATH):
        with open(PATH, encoding="utf8") as fh:
            out.update({k: v for k, v in (yaml.safe_load(fh) or {}).items() if k in DEFAULTS})
    out.update({k: v for k, v in json.loads(os.environ.get("SLAB_FLOOR", "{}")).items() if k in DEFAULTS})   # the search of another floor runs in its own processes
    return out


def save(values):
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, "w", encoding="utf8") as fh:
        yaml.safe_dump(values, fh, sort_keys=False, allow_unicode=True)
