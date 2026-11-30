"""The design of experiments of the module surrogate: the variables, their ranges and the sets of designs the FE solves.

Variables (table VARIABLES, ranges set by the user 2026-11-19 for n_L, n_E, e_x, e_y; the others from 12_MDO and the pilot):
  geometry       a, b, gamma, h, e_x, e_y           continuous; c follows from the flat-dihedral rule c = a (1 - sin g) / cos^2 g
  reinforcement  n_L (1-2), n_E (0-6)               integers, mapped to evenly used levels
                 A_f (1.0-3.5 on 0.5)                discrete levels
                 s_W, s_F                            continuous roving spacings of the webs and of the bottom-flange strip
  thickenings    dh_e, dh_t                          the excess over the 12_MDO rule minima, so every sample can be built:
                     h_e = h_e,min(n_E, A_f, h) + dh_e      (slab_capacity.e_h_of)
                     h_t = h_t,min(n_L, A_f, h, gamma, b, L_z) + dh_t   (slab_capacity.facet_thickening)

Sampling: scrambled Halton sequence. With 13 variables and 128-200 points, scrambled Sobol leaves half of the 2-D projections of
its dimensions 8-12 empty (every pair of them, any scramble: 32 of 64 cells of an 8 x 8 grid empty), scrambled Halton at most 12 at
128 points and 6 at 200 (pure random 13 and 7, optimised LHS 12 at 128). Halton is a sequence like Sobol, so a longer design extends a shorter one (screening -> fill),
which an LHS cannot do, and it needs no power-of-two size. worst_gap() measures this; the test checks it.

Sets (train / validation / test, user 2026-11-19: "you also need a validation set"; 251 runs in all):
  reference   WB2.0 as built (a 120, b 330, gamma 0.524, h 15, e_x 40, e_y 20, one layer, s 12.7, no thickenings), trains
  screening   points 0-31 of the main sequence, train
  fill        points 32-179 of the main sequence, train: 180 training modules with the screening (+ the reference)
  validation  30 points of a second, independent sequence: choose the settings (kernel, shapes, inputs kept, GP or MLP, when to
              stop adding runs); used as often as needed, never for fitting
  test        30 points of a third, independent sequence: the error that is reported, looked at once at the end
  noise       5 screening designs, each with two more meshes (mesh size x 0.95 and x 1.05): the scatter of the FE; not trained on
A sample the module package cannot build, or whose load band is empty, is replaced by the next point of its sequence.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .design import Design, c_from_a_gamma
from .paths import MDO_SCRIPTS
from .timing import hms


@dataclass(frozen=True)
class Variable:
    name: str
    kind: str                 # "continuous", "integer" or "levels"
    lo: float
    hi: float
    step: float = 0.0         # integer: 1; levels: the step between levels; continuous: the rounding (0 = none)
    unit: str = ""
    symbol: str = ""
    source: str = ""

    def levels(self) -> np.ndarray:
        return np.round(np.arange(self.lo, self.hi + 0.5 * self.step, self.step), 6)

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        """A coordinate of the unit cube to the variable: continuous scaled (and rounded), integers and levels on equal shares."""
        u = np.clip(np.asarray(u, float), 0.0, 1.0 - 1e-12)
        if self.kind == "continuous":
            x = self.lo + u * (self.hi - self.lo)
            return np.round(x / self.step) * self.step if self.step else x
        lv = self.levels()
        return lv[np.minimum((u * len(lv)).astype(int), len(lv) - 1)]


VARIABLES = (
    Variable("a", "continuous", 100.0, 160.0, 0.1, "mm", "a", "pilot_m7"),
    Variable("b", "continuous", 280.0, 380.0, 0.1, "mm", "b", "pilot_m7"),
    Variable("gamma", "continuous", 0.48, 0.60, 0.001, "rad", "\\gamma", "pilot_m7"),
    Variable("h", "continuous", 15.0, 50.0, 0.1, "mm", "h", "12_MDO h_min, h_max"),
    Variable("e_x", "continuous", 0.0, 50.0, 0.1, "mm", "e_x", "user 2026-11-19"),
    Variable("e_y", "continuous", 5.0, 50.0, 0.1, "mm", "e_y", "user 2026-11-19 (0 to 50); 5: the load band 2 e_y of the test needs e_y > 0"),
    Variable("n_L", "integer", 1, 2, 1, "", "n_L", "user 2026-11-19"),
    Variable("n_E", "integer", 0, 6, 1, "", "n_E", "user 2026-11-19"),
    Variable("A_f", "levels", 1.0, 3.5, 0.5, "", "A_f", "12_MDO search levels (open: the user named A_f without a range)"),
    Variable("s_W", "continuous", 10.0, 20.0, 0.1, "mm", "s_W", "12_MDO S_MIN, S_MAX"),
    Variable("s_F", "continuous", 10.0, 20.0, 0.1, "mm", "s_F", "12_MDO S_MIN, S_MAX"),
    Variable("dh_e", "continuous", 0.0, 15.0, 0.1, "mm", "\\Delta h_e", "h_e = h_e,min + dh_e <= 60 (12_MDO e_h_max)"),
    Variable("dh_t", "continuous", 0.0, 5.0, 0.1, "mm", "\\Delta h_t", "h_t = h_t,min + dh_t"),
)
NAMES = tuple(v.name for v in VARIABLES)
REFERENCE = dict(a=120.0, b=330.0, gamma=0.524, h=15.0, e_x=40.0, e_y=20.0, n_L=1, n_E=0, A_f=1.0, s_W=12.7, s_F=12.7,
                 h_e=0.0, h_t=0.0)                       # WB2.0 as built: outside the casting rule of 12_MDO (h_t,min 5.5 mm)
SETS = dict(screening=32, fill=148, validation=30, test=30, noise=5)   # 251 runs (user 2026-11-19: "scale it to 200-250", "a validation set")
TRAIN = ("reference", "screening", "fill")
NOISE_MESH = (0.95, 1.05)
H_E_MAX = 60.0


def table() -> pd.DataFrame:
    """The variables as a table: symbol, kind, range, step, unit, source."""
    return pd.DataFrame([dict(variable=v.name, symbol=v.symbol, kind=v.kind, lo=v.lo, hi=v.hi, step=v.step, unit=v.unit, source=v.source)
                         for v in VARIABLES])


def _mdo():
    p = str(MDO_SCRIPTS)                                   # 12_MDO of the thesis: stage 08 here (optional)
    if p not in sys.path:
        sys.path.insert(0, p)
    import slab_capacity as sc
    return sc


def thickenings(row: dict, L_z: float) -> dict:
    """h_e and h_t of a sample: the 12_MDO rule minima plus the sampled excess."""
    sc = _mdo()
    r = dict(h=row["h"], A_f=row["A_f"], n_L=int(row["n_L"]), gamma=row["gamma"], b=row["b"], L_z=L_z)
    h_e_min = float(sc.e_h_of(r, int(row["n_E"])))
    h_t_min = float(sc.facet_thickening(r))
    return dict(h_e_min=h_e_min, h_t_min=h_t_min, h_e=round(min(H_E_MAX, h_e_min + row["dh_e"]), 1), h_t=round(h_t_min + row["dh_t"], 1))


def check(row: dict) -> dict:
    """The measured row of a sample (geometry stage of wbpipe: module built, supports and load band of the test found) with its
    thickenings; raises geometry.InvalidDesign otherwise."""
    from .config import Solver
    from .geometry import case_of, describe
    d = Design(a=row["a"], b=row["b"], gamma=row["gamma"], e_x=row["e_x"], e_y=row["e_y"], h=row["h"])
    g = describe(d)
    case_of(d, Solver(law="linear"), "check")
    out = dict(row, c=d.c, L_x=g["L_x"], L_y=g["L_y"], L_z=g["L_z"], span_m=g["span_m"], area_m2=g["area_m2"], volume_l=g["volume_l"])
    if "h_e" not in row:
        out.update(thickenings(row, g["L_z"]))
    return out


def uid(row: dict) -> str:
    keys = dict(a=row["a"], b=row["b"], gamma=row["gamma"], h=row["h"], e_x=row["e_x"], e_y=row["e_y"], n_L=int(row["n_L"]), n_E=int(row["n_E"]),
                A_f=float(row["A_f"]), s_W=row["s_W"], s_F=row["s_F"], h_e=row["h_e"], h_t=row["h_t"])
    f = float(row.get("mesh_factor", 1.0) or 1.0)
    if f != 1.0:                                           # a noise run: the same design on another mesh is another result
        keys["mesh_factor"] = f
    return hashlib.sha256(json.dumps({k: float(v) for k, v in keys.items()}, sort_keys=True).encode()).hexdigest()[:10]


def _sequence(seed: int):
    return qmc.Halton(d=len(VARIABLES), scramble=True, seed=seed)


def worst_gap(u: np.ndarray, cells: int = 8) -> int:
    """The most empty cells of a cells x cells grid over every 2-D projection of the points: the hole the worst pair of variables
    leaves (random points: about cells^2 exp(-n / cells^2) empty)."""
    d, out = u.shape[1], 0
    for i in range(d):
        for j in range(i + 1, d):
            H, _, _ = np.histogram2d(u[:, i], u[:, j], bins=cells, range=[[0, 1], [0, 1]])
            out = max(out, int((H == 0).sum()))
    return out


def _row(u: np.ndarray) -> dict:
    return {v.name: float(v.from_unit(u[k])) for k, v in enumerate(VARIABLES)}


def _take(seq_u: np.ndarray, start: int, n: int, log=print) -> tuple[list[dict], int]:
    """n valid samples from the sequence, from index start on; an invalid sample is replaced by the next point."""
    from .geometry import InvalidDesign
    out, k, bad = [], start, 0
    while len(out) < n:
        if k >= len(seq_u):
            raise RuntimeError("the sequence ran out: more than three quarters of the samples are invalid")
        row = _row(seq_u[k])
        try:
            out.append(dict(check(row), seq=k))
        except InvalidDesign as e:
            bad += 1
            log(f"  sample {k} invalid ({e}); replaced by the next point")
        k += 1
    return out, bad


def build(seed: int = 1, sets: dict | None = None, log=print) -> pd.DataFrame:
    """Every design of the DoE, one row each: set, index in its sequence, the variables, the derived c, h_e, h_t and the measures.
    Noise rows repeat a screening design with mesh factor 0.95 and 1.05 (factor 1 is the screening run itself)."""
    t0 = time.time()
    sets = dict(SETS, **(sets or {}))
    main = _sequence(seed).random(4 * (sets["screening"] + sets["fill"]))
    test = _sequence(seed + 1000).random(4 * sets["test"])
    val = _sequence(seed + 2000).random(4 * sets["validation"])
    rows = [dict(check(dict(REFERENCE)), set="reference", seq=-1)]
    scr, bad1 = _take(main, 0, sets["screening"], log)
    rows += [dict(r, set="screening") for r in scr]
    fill, bad2 = _take(main, scr[-1]["seq"] + 1, sets["fill"], log) if sets["fill"] else ([], 0)
    rows += [dict(r, set="fill") for r in fill]
    va, bad3 = _take(val, 0, sets["validation"], log)
    rows += [dict(r, set="validation") for r in va]
    te, bad4 = _take(test, 0, sets["test"], log)
    rows += [dict(r, set="test") for r in te]
    bad3 += bad4
    for r in scr[: sets["noise"]]:
        rows += [dict(r, set="noise", mesh_factor=f) for f in NOISE_MESH]
    df = pd.DataFrame(rows)
    df["mesh_factor"] = df["mesh_factor"].fillna(1.0) if "mesh_factor" in df else 1.0
    df["uid"] = [uid(r) for r in df.to_dict("records")]
    df["n_L"] = df["n_L"].astype(int); df["n_E"] = df["n_E"].astype(int)
    df.attrs.update(invalid=bad1 + bad2 + bad3, seconds=time.time() - t0)
    log(f"doe: {len(df)} rows ({', '.join(f'{k} {int((df.set == k).sum())}' for k in ('reference', 'screening', 'fill', 'validation', 'test', 'noise'))}), "
        f"{bad1 + bad2 + bad3} invalid samples replaced, {hms(time.time() - t0)}")
    return df


def load_or_build(path: Path, recalculate: bool = False, seed: int = 1, log=print) -> pd.DataFrame:
    """The DoE from disk; built (about a second per design, the module package builds every one) when missing or recalculate."""
    path = Path(path)
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    df = build(seed=seed, log=log)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def balance(df: pd.DataFrame) -> pd.DataFrame:
    """How often each level of the integer and level variables appears in a set of rows: the check that the sequence uses them evenly."""
    out = []
    for v in VARIABLES:
        if v.kind != "continuous":
            n = df[v.name].value_counts().sort_index()
            out += [dict(variable=v.name, level=float(k), count=int(c)) for k, c in n.items()]
    return pd.DataFrame(out)
