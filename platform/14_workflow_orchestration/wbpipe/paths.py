"""Where the packages of the workflow live, and the one place that puts them on the import path.

Layout of this repository (the stage folders of the top README): the geometry package ``waterbomb`` in stage 01, its pages
(assembly finder, façade) in stage 02, the FE solver ``fesolver`` in stage 05, the MDO scripts in stage 08, the scan app in
stage 11. Stages that are not in the repository yet are optional: the parts of the app that need them stay off.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROD = HERE.parent                                                   # platform/14_workflow_orchestration
REPO = PROD.parents[1]                                               # the repository root
PROD_REL = PROD.relative_to(REPO).as_posix()                         # the stage folder inside the tree (the jobs cd there)
PHD = REPO                                                           # the tree the workflow runs in (PhD/ in the thesis tree)
WATERBOMB = REPO / "1_geometry" / "01_differentiable_geometry"       # package waterbomb (geometry)
GEO_SCRIPTS = REPO / "1_geometry" / "02_assembly_design" / "scripts" # the backward pages: assembly finder, façade
MODELING = REPO / "2_simulation" / "05_nonlinear_solver"             # package fesolver (FE solver)
MDO = REPO / "3_optimization" / "08_design_optimization"             # optional: the MDO of the thesis (slab_app, mdo_surrogate)
MDO_SCRIPTS = MDO / "scripts"
SCANS = REPO / "4_experiments" / "11_scan_to_simulation"             # optional: the scan app
RUNS = PROD / "runs"                                                 # default output root, one folder per run (not tracked by git)

#: the folders whose source a run's manifest checks for uncommitted changes (relative to PHD)
TRACKED = (WATERBOMB.relative_to(REPO).as_posix() + "/waterbomb", MODELING.relative_to(REPO).as_posix() + "/fesolver",
           PROD_REL + "/wbpipe")


def modeling() -> Path:
    """The solver tree whose fesolver the solver stage imports and hashes: WBPIPE_MODELING when set (a frozen copy, as the
    tests use while fesolver is being edited, or another checkout), stage 05 of this tree otherwise. Read at call time."""
    p = os.environ.get("WBPIPE_MODELING")
    return Path(p) if p else MODELING


def add_thesis_packages() -> None:
    """Make ``waterbomb`` and ``fesolver`` importable (pip-installed in the image, from the tree otherwise)."""
    m = modeling()
    for p in (WATERBOMB, m, m / "outputs"):                  # outputs/: module_calibration, the constants nlrun reads
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
        elif m != MODELING and p != WATERBOMB:               # an override goes before stage 05 (spawned workers inherit sys.path)
            sys.path.remove(s); sys.path.insert(0, s)


def mdo_scripts() -> Path | None:
    """The MDO scripts (12_MDO of the thesis, stage 08 here) when they are in this repository, else None."""
    return MDO_SCRIPTS if MDO_SCRIPTS.is_dir() else None
