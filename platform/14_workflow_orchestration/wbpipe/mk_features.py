"""The M-k section tool on every design of the linear DoE: the stiffness and the cracking load of the module as a beam.

User, 24 Nov 2026: "can you run the linear doe in the M-K tool and add it to the bayesian optimnization and do the same benchmark as you
did for the linear?" (this lifts, for this study, the rule of 19 Nov 2026 that the surrogates hold no M-k results).

The M-k tool is fesolver.moment_curvature (Spartali 2024, Sec. 3.4): plane sections, N = 0, one equilibrium per curvature kappa. It runs
on the cut of the module at mid-span (y_0 = 0.5 mm), the full module E alone, with the reinforcement of the design laid as 12_MDO lays it
(slab_capacity: n_L full layers, n_E extra layers in the strip 2 e_x, A_f, s_W, s_F) and the thickenings the FE model holds (h_e_fe, h_t_fe).
The material is that of the FE runs (fesolver.presets.wb20_material). One design takes about 0.7 s.

From the M-k curve of one design:
    EI_0   the uncracked bending stiffness, M / kappa at the first curvature
    M_cr   the moment at which the lowest concrete fibre reaches f_t / E_c, eps_0 + kappa (z_0 - z_min) = f_t / E_c
    M_ru   the moment at which the first roving reaches f_ru (the M-k's first failure, if it is the rovings)
The module is a simply supported beam of span L = 2 |y_H| (the support lines of the FE case at the points H) loaded by the band of the
FE case, taken as two line loads F/2 at y = +-e_y, a distance a = L/2 - e_y from the supports:
    M(mid-span) = F a / 2,      w(mid-span) = F a (3 L^2 - 4 a^2) / (48 EI_0)
    k^MK    = 48 EI_0 / (a (3 L^2 - 4 a^2))
    F_cr^MK = 2 (M_cr - M_g) / a,     M_g = G L / 8, G the self-weight of the module (the FE F_cr holds the self-weight too)
    w_cr^MK = F_cr^MK / k^MK
    F_ru^MK = 2 (M_ru - M_g) / a

    python -m wbpipe.mk_features            # the DoE designs and the BO candidates, cached in runs/surrogate/fe_elastic/mk/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import fw_surrogate as fs
from .timing import hms

MK = fs.STAGE / "mk"
DESIGNS_CSV = MK / "mk_designs.csv"
CANDIDATES_CSV = MK / "mk_candidates.csv"
INPUTS = ("a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t")
MK_COLUMNS = ("L_mm", "EI0_Nmm2", "M_cr_Nmm", "M_ru_Nmm", "k_MK_kN_mm", "F_cr_MK_kN", "w_cr_MK_mm", "F_ru_MK_kN")
G_ACC = 9.81                            # m/s^2


def key_of(design: dict) -> str:
    """The identity of a design for the M-k tool: its 13 inputs (the mesh plays no part, so the noise runs share the key of their design)."""
    values = {name: round(float(design[name]), 6) for name in INPUTS}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]


def material() -> dict:
    """The material of the FE runs in the keys of the M-k tool; G_F, s and eps_cu (not used before cracking) from the LC3 set."""
    from fesolver import moment_curvature as mc
    from fesolver.presets import wb20_material
    mat, _ = wb20_material()
    m = dict(mc.LC3)
    m["E_c"] = float(mat["E_c"])
    m["f_c"] = float(mat["f_c"])
    m["f_t"] = float(mat["f_ct"])
    m["E_r"] = float(mat["E_r"])
    m["f_ru"] = float(mat["f_ru"])
    m["A_warp"] = float(mat["A_warp"])
    m["rho_c"] = float(mat["rho_c"])     # kg/mm^3
    return m


def section(design: dict, m: dict):
    """The cut of module E at y_0 = 0.5 mm with the reinforcement of 12_MDO (slab_capacity.section) and the FE thickenings."""
    from fesolver import moment_curvature as mc
    from .mdo_fe import slab
    from .design import Design
    sc = slab().sc
    d = Design(a=design["a"], b=design["b"], gamma=design["gamma"], e_x=design["e_x"], e_y=design["e_y"], h=design["h"])
    r = dict(design)
    r["c"] = d.c
    r["n_L"] = int(round(design["n_L"]))
    r["n_E"] = int(round(design["n_E"]))
    r["e_h"] = float(design["h_e"])
    a_f = sc.area_factor(r)
    a_flange = m["A_warp"] * a_f * sc.S_GRID / sc.flange_spacing(r)      # A_f x A_warp smeared over s_F
    a_web = m["A_warp"] * a_f * sc.S_GRID / sc.web_spacing(r)            # ... over s_W
    m_sec = dict(m, A_warp=a_flange)
    sec = mc.folded(r, n_l=r["n_L"], y_0=0.5, m=m_sec, n_z=200, n_e=r["n_E"], e_h=r["e_h"], a_e=a_flange,
                    cover=sc.COVER_B, cover_top=sc.COVER, gap=sc.GAP, t_layer=sc.t_grid(a_f), t_x=float(design["h_t"]), only=("E",))
    web = ~sec.is_flange & ~sec.is_strip
    sec.a_r[web] = a_web
    return sec, d


def span_of(d) -> float:
    """L = 2 |y_H|, the distance of the two support lines of the FE case [mm]."""
    from .geometry import corner_points, solid_of
    mod, _ = solid_of(d)
    P = corner_points(mod)
    return 2.0 * abs(float(P["H"][1]))


def mk_design(design: dict, self_weight: bool = True) -> dict:
    """The M-k values of one design (see the module text); NaN where the M-k tool gives none. self_weight False: M_g = 0 (the geometry
    DoE runs without self-weight)."""
    t0 = time.time()
    m = material()
    out = dict(key=key_of(design))
    try:
        sec, d = section(design, m)
        L = span_of(d)
        mk = sec.moment_curvature(m)
    except Exception as e:                                  # a design the M-k tool cannot cut
        out["error"] = f"{type(e).__name__}: {e}"
        for name in MK_COLUMNS:
            out[name] = math.nan
        out["seconds"] = time.time() - t0
        return out
    kappa = mk["kappa"]
    M = mk["M"]
    eps_0 = mk["eps_0"]
    EI0 = float(M[1] / kappa[1])                             # index 0 is the origin
    # cracking: the lowest concrete fibre reaches f_t / E_c
    e_cr = m["f_t"] / m["E_c"]
    z_low = float(sec.z.min())
    eps_low = eps_0 + kappa * (sec.z_0 - z_low)
    M_cr = math.nan
    for i in range(1, len(kappa)):
        if eps_low[i] >= e_cr:
            t = (e_cr - eps_low[i - 1]) / (eps_low[i] - eps_low[i - 1])
            M_cr = float(M[i - 1] + t * (M[i] - M[i - 1]))
            break
    M_ru = math.nan
    if mk["first"] is not None and mk["first"][0] == "rovings":
        M_ru = float(mk["first"][2])
    # the module as a beam: two loads F/2 at y = +-e_y
    a = L / 2.0 - float(design["e_y"])
    k_MK = 48.0 * EI0 / (a * (3.0 * L ** 2 - 4.0 * a ** 2))          # N/mm
    G = float(design["volume_l"]) * 1e6 * m["rho_c"] * G_ACC          # N; volume_l [l] = 1e6 mm^3
    M_g = G * L / 8.0 if self_weight else 0.0
    F_cr = 2.0 * (M_cr - M_g) / a                                     # N
    F_ru = 2.0 * (M_ru - M_g) / a
    out["L_mm"] = L
    out["EI0_Nmm2"] = EI0
    out["M_cr_Nmm"] = M_cr
    out["M_ru_Nmm"] = M_ru
    out["k_MK_kN_mm"] = k_MK * 1e-3
    out["F_cr_MK_kN"] = F_cr * 1e-3 if F_cr > 0 else math.nan
    out["w_cr_MK_mm"] = F_cr / k_MK if F_cr > 0 else math.nan
    out["F_ru_MK_kN"] = F_ru * 1e-3 if F_ru > 0 else math.nan
    out["seconds"] = time.time() - t0
    return out


def beam_deflection_two_loads(mk: dict, F: float, L: float, a: float, n: int = 801) -> float:
    """Mid-span deflection [mm] of the simply supported beam of span L under two loads F/2 at a from each support, from the M-k curve
    (Spartali 2024, Eq. 3.41, by virtual work): w = int_0^L kappa(M(y)) m(y) dy, M(y) = F/2 min(y, a, L - y), m(y) = min(y, L - y) / 2
    the moment of a unit force at mid-span, kappa(M) from the ascending branch of the M-k curve. inf past the largest moment."""
    y = np.linspace(0.0, L, n)
    M_y = 0.5 * F * np.minimum(np.minimum(y, L - y), a)
    m_unit = np.minimum(y, L - y) / 2.0
    i = int(np.argmax(mk["M"]))
    M_asc = np.maximum.accumulate(mk["M"][:i + 1])
    k_asc = mk["kappa"][:i + 1]
    if M_y.max() > M_asc[-1] * (1.0 + 1e-9):
        return math.inf
    kappa_y = np.interp(M_y, M_asc, k_asc)
    return float(np.trapezoid(kappa_y * m_unit, y))


def mk_curve(design: dict, n_points: int = 60) -> dict:
    """The force-deflection curve of one design from the M-k tool, no self-weight: the module as a simply supported beam of span L (the
    support lines of the FE case) under two loads F/2 at y = +-e_y. Returns the cracking point (w_cr, F_cr: the lowest concrete fibre at
    f_t / E_c), the peak (w_max, F_max: the largest moment of the M-k curve, F_max = 2 M_R / a), the first failure at the peak (rovings or
    concrete), the stiffness k and the curve (w, F) up to the peak [mm, kN]. NaN values if the M-k tool gives none."""
    t0 = time.time()
    m = material()
    out = dict(F_cr_kN=math.nan, w_cr_mm=math.nan, F_max_kN=math.nan, w_max_mm=math.nan, k_kN_mm=math.nan, failure="",
               w=np.array([]), F=np.array([]))
    try:
        sec, d = section(design, m)
        L = span_of(d)
        mk = sec.moment_curvature(m)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        out["seconds"] = time.time() - t0
        return out
    kappa = mk["kappa"]
    M = mk["M"]
    eps_low = mk["eps_0"] + kappa * (sec.z_0 - float(sec.z.min()))
    e_cr = m["f_t"] / m["E_c"]
    M_cr = math.nan
    for i in range(1, len(kappa)):
        if eps_low[i] >= e_cr:
            t = (e_cr - eps_low[i - 1]) / (eps_low[i] - eps_low[i - 1])
            M_cr = float(M[i - 1] + t * (M[i] - M[i - 1]))
            break
    a = L / 2.0 - float(design["e_y"])
    M_R = float(mk["M_R"])
    F_max = 2.0 * M_R / a
    F_cr = 2.0 * M_cr / a
    w_max = beam_deflection_two_loads(mk, F_max, L, a)
    w_cr = beam_deflection_two_loads(mk, F_cr, L, a) if np.isfinite(F_cr) else math.nan
    EI0 = float(M[1] / kappa[1])
    k = 48.0 * EI0 / (a * (3.0 * L ** 2 - 4.0 * a ** 2))
    Fs = np.linspace(0.0, F_max, n_points)
    if np.isfinite(F_cr):
        Fs = np.unique(np.concatenate([Fs, [F_cr]]))
    ws = np.array([beam_deflection_two_loads(mk, F, L, a) for F in Fs])
    out.update(L_mm=L, a_mm=a, F_cr_kN=F_cr * 1e-3, w_cr_mm=w_cr, F_max_kN=F_max * 1e-3, w_max_mm=w_max, k_kN_mm=k * 1e-3,
               failure=mk["first"][0] if mk["first"] else "end of curve", w=ws, F=Fs * 1e-3, seconds=time.time() - t0)
    return out


def _one(design: dict, self_weight: bool = True) -> dict:
    from .paths import add_thesis_packages
    add_thesis_packages()
    return mk_design(design, self_weight)


def run_many(designs: list[dict], processes: int = 8, log=print, self_weight: bool = True) -> pd.DataFrame:
    """mk_design of every design, in parallel; one row per design."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=processes) as pool:
        for i, r in enumerate(pool.map(partial(_one, self_weight=self_weight), designs, chunksize=4)):
            rows.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(designs):
                log(f"M-k: {i + 1}/{len(designs)} designs, {hms(time.time() - t0)}")
    return pd.DataFrame(rows)


def doe_designs(folder: Path = fs.FW) -> list[dict]:
    """The 13 inputs (the FE thickenings) and V of every ok FE run of the linear DoE, one per key."""
    seen = {}
    for f in sorted(folder.glob("*_*.json")):
        q = json.loads(f.read_text())
        if not q["ok"]:
            continue
        d = q["design"]
        x = {}
        for name in INPUTS:
            if name == "h_e":
                x[name] = float(d["h_e_fe"])
            elif name == "h_t":
                x[name] = float(d["h_t_fe"])
            else:
                x[name] = float(d[name])
        x["volume_l"] = float(d["volume_l"])
        seen[key_of(x)] = x
    return list(seen.values())


def designs_table(recalculate: bool = False, processes: int = 8, log=print) -> pd.DataFrame:
    """The M-k values of every DoE design, saved and reloaded: DESIGNS_CSV (recalculate=True runs them again)."""
    if DESIGNS_CSV.exists() and not recalculate:
        return pd.read_csv(DESIGNS_CSV)
    t0 = time.time()
    designs = doe_designs()
    table = run_many(designs, processes, log)
    table.insert(1, "seconds_all", time.time() - t0)
    MK.mkdir(parents=True, exist_ok=True)
    table.to_csv(DESIGNS_CSV, index=False)
    log(f"M-k of {len(table)} DoE designs: {hms(time.time() - t0)} -> {DESIGNS_CSV}")
    return table


def candidates_table(n: int = 3000, recalculate: bool = False, processes: int = 8, log=print) -> pd.DataFrame:
    """The BO candidates of wbpipe.fw_surrogate.candidates(n) with their M-k values, saved and reloaded: CANDIDATES_CSV."""
    if CANDIDATES_CSV.exists() and not recalculate:
        return pd.read_csv(CANDIDATES_CSV)
    t0 = time.time()
    C = fs.candidates(n)
    C["h_e"] = C["h_e_fe"]
    C["h_t"] = C["h_t_fe"]
    designs = []
    for _, r in C.iterrows():
        x = {name: float(r[name]) for name in INPUTS}
        x["volume_l"] = float(r["volume_l"])
        designs.append(x)
    mk = run_many(designs, processes, log)
    out = pd.concat([C.reset_index(drop=True), mk.reset_index(drop=True)], axis=1)
    MK.mkdir(parents=True, exist_ok=True)
    out.to_csv(CANDIDATES_CSV, index=False)
    log(f"M-k of {len(out)} candidates: {hms(time.time() - t0)} -> {CANDIDATES_CSV}")
    return out


def attach(df: pd.DataFrame, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """df (rows with the 13 inputs) with the M-k columns of its designs, joined on the key."""
    table = designs_table() if table is None else table
    keys = []
    for _, r in df.iterrows():
        keys.append(key_of({name: r[name] for name in INPUTS}))
    out = df.copy()
    out["key"] = keys
    cols = ["key"] + list(MK_COLUMNS)
    return out.merge(table[cols], on="key", how="left")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wbpipe.mk_features")
    ap.add_argument("--candidates", type=int, default=3000)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--recalculate", action="store_true")
    a = ap.parse_args(argv)
    from .paths import add_thesis_packages
    add_thesis_packages()
    designs_table(a.recalculate, a.processes)
    candidates_table(a.candidates, a.recalculate, a.processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
