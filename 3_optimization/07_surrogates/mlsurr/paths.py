"""Where things live, and the one place that puts the thesis packages (waterbomb, fesolver, wbpipe) on the import path.
They are used read-only: 07_surrogates never writes outside its own folder."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ML = HERE.parent                                    # 3_optimization/07_surrogates
REPO = ML.parents[1]                                # the repository root
WATERBOMB = REPO / "1_geometry" / "01_differentiable_geometry"
MODELING = REPO / "2_simulation" / "05_nonlinear_solver"
PRODUCTION = REPO / "platform" / "14_workflow_orchestration"
RUNS = PRODUCTION / "runs"
OUT = ML / "outputs"
CACHE = OUT / "cache"


def add_thesis_packages() -> None:
    for p in (WATERBOMB, MODELING, MODELING / "outputs", PRODUCTION):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def hms(sec: float) -> str:
    """Computing time as 0h00m00s, the form of every result of the thesis."""
    sec = int(round(sec))
    return "%dh%02dm%02ds" % (sec // 3600, sec % 3600 // 60, sec % 60)
