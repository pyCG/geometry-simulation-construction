"""The geometry DoE of the module surrogate: only the geometry and the layers vary, everything else is that of WB2.0.

User, 23 Nov 2026: "can we let the design variables a, b, c, e_x, e_y, gamma, n_L, h in the DoE ... with linear elastic concrete and
rovings, with roving rupture and without self-weight", run on MIT Engaging; "keep c from a and gamma, but c will not be an input, as it
correlates". So 7 variables are sampled; c follows from the flat-dihedral rule c = a (1 - sin g) / cos^2 g (wbpipe.design) and is
recorded for every design, but it is not an input of the surrogate.

  sampled   a, b, gamma, h, e_x, e_y    continuous, the ranges of wbpipe.doe.VARIABLES
            n_L                         1 or 2 textile layers, equal shares
  derived   c                           flat-dihedral rule, recorded only
  fixed     n_E = 0, A_f = 1.0, s_W = s_F = 12.7 mm, h_e = h_t = 0     the reinforcement and thickenings of WB2.0 as built
            (no facet thickening, so the step of h_t from 0 to 2 mm of the first DoE is gone)

Sets as in wbpipe.doe, from scrambled Halton sequences in 7 dimensions: reference (WB2.0) 1, screening 20, fill 100 (training 121),
validation 25 and test 25 from their own sequences, noise 5 screening designs on the meshes 0.95 and 1.05 l_e: 181 runs. The FE campaign
runs them with wbpipe.doe_fe (law "elastic", self-weight off) into runs/surrogate/fe_elastic_geo/.

    python -m wbpipe.doe_geo            # writes runs/surrogate/doe_geo.csv (about a second per design: every module is built)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from . import doe
from .paths import PROD
from .timing import hms

VARIABLES = tuple(v for v in doe.VARIABLES if v.name in ("a", "b", "gamma", "h", "e_x", "e_y", "n_L"))
FIXED = dict(n_E=0, A_f=1.0, s_W=12.7, s_F=12.7, h_e=0.0, h_t=0.0)       # WB2.0 as built
SETS = dict(screening=20, fill=100, validation=25, test=25, noise=5)
CSV = PROD / "runs" / "surrogate" / "doe_geo.csv"
STAGE = PROD / "runs" / "surrogate" / "fe_elastic_geo"
#: the geometry DoE with one textile layer (user, 24 Nov 2026: "try to use only a, b, gamma, h, e_x, e_y, 1 layer reinf, fixed"):
#: 6 sampled variables, n_L = 1 and the rest of the WB2.0 reinforcement fixed; run locally into STAGE_1L (the 7-variable DoE runs on Engaging)
VARIABLES_1L = tuple(v for v in VARIABLES if v.name != "n_L")
FIXED_1L = dict(FIXED, n_L=1)
CSV_1L = PROD / "runs" / "surrogate" / "doe_geo_1L.csv"
STAGE_1L = PROD / "runs" / "surrogate" / "fe_elastic_geo_1L"


def _row(u: np.ndarray, variables=VARIABLES, fixed=FIXED) -> dict:
    """One design from a point of the unit cube: the sampled variables, the fixed ones."""
    row = {}
    for k, v in enumerate(variables):
        row[v.name] = float(v.from_unit(u[k]))
    row.update(fixed)
    return row


def _take(seq_u: np.ndarray, start: int, n: int, log=print, variables=VARIABLES, fixed=FIXED) -> tuple[list[dict], int]:
    """n valid designs from the sequence, from index start on; a design the module package cannot build is replaced by the next point."""
    from .geometry import InvalidDesign
    out = []
    k = start
    bad = 0
    while len(out) < n:
        if k >= len(seq_u):
            raise RuntimeError("the sequence ran out: more than three quarters of the samples are invalid")
        try:
            out.append(dict(doe.check(_row(seq_u[k], variables, fixed)), seq=k))
        except InvalidDesign as e:
            bad += 1
            log(f"  sample {k} invalid ({e}); replaced by the next point")
        k += 1
    return out, bad


def build(seed: int = 1, log=print, variables=VARIABLES, fixed=FIXED) -> pd.DataFrame:
    """Every design of the geometry DoE, one row each: set, index in its sequence, the variables, c and the measures of the module."""
    t0 = time.time()
    d = len(variables)
    main = qmc.Halton(d=d, scramble=True, seed=seed).random(4 * (SETS["screening"] + SETS["fill"]))
    val = qmc.Halton(d=d, scramble=True, seed=seed + 2000).random(4 * SETS["validation"])
    test = qmc.Halton(d=d, scramble=True, seed=seed + 1000).random(4 * SETS["test"])
    reference = {v.name: doe.REFERENCE[v.name] for v in variables}
    reference.update(fixed)
    rows = [dict(doe.check(reference), set="reference", seq=-1)]
    scr, bad = _take(main, 0, SETS["screening"], log, variables, fixed)
    rows += [dict(r, set="screening") for r in scr]
    fill, b = _take(main, scr[-1]["seq"] + 1, SETS["fill"], log, variables, fixed)
    bad += b
    rows += [dict(r, set="fill") for r in fill]
    va, b = _take(val, 0, SETS["validation"], log, variables, fixed)
    bad += b
    rows += [dict(r, set="validation") for r in va]
    te, b = _take(test, 0, SETS["test"], log, variables, fixed)
    bad += b
    rows += [dict(r, set="test") for r in te]
    for r in scr[: SETS["noise"]]:
        for f in doe.NOISE_MESH:
            rows.append(dict(r, set="noise", mesh_factor=f))
    df = pd.DataFrame(rows)
    df["mesh_factor"] = df["mesh_factor"].fillna(1.0)
    df["uid"] = [doe.uid(r) for r in df.to_dict("records")]
    df["n_L"] = df["n_L"].astype(int)
    df["n_E"] = df["n_E"].astype(int)
    counts = ", ".join(f"{k} {int((df['set'] == k).sum())}" for k in ("reference", "screening", "fill", "validation", "test", "noise"))
    log(f"geometry doe: {len(df)} rows ({counts}), {bad} invalid samples replaced, worst 2-D gap of the training points "
        f"{doe.worst_gap(main[: len(scr) + len(fill)])} of 64 cells, {hms(time.time() - t0)}")
    return df


def load_or_build(path: Path = CSV, recalculate: bool = False, log=print, one_layer: bool = False) -> pd.DataFrame:
    """The geometry DoE from disk, built when missing; one_layer: the 6-variable DoE with n_L = 1 (CSV_1L)."""
    if one_layer:
        path = CSV_1L
    path = Path(path)
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    if one_layer:
        df = build(log=log, variables=VARIABLES_1L, fixed=FIXED_1L)
    else:
        df = build(log=log)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    import sys
    load_or_build(recalculate=True, one_layer="--one-layer" in sys.argv)
