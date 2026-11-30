"""Paths of the folders these scripts build on: 10_Modeling (mesh, elements, constraints), the
campaign data of 12_MDO and 04_Materials, and the local copy of the figure style (house_style.py).

The scripts came from the former 15_Homogenization folder (2026-11-15); only the loaders and the
earlier nonlinear FEA (damage, damage_steps, fea_steps) are still used, by 10_Modeling/outputs."""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent                                   # PhD/10_Modeling/legacy_fea; here 2_simulation/03_material_calibration
# Public repository (29 Nov 2026): the campaign data of 04_Materials and 12_MDO is not published; WB_LAB_DATA is a folder
# laid out as the PhD folder that holds it (see outputs/_paths.py). The solver is stage 05.
PHD = Path(os.environ.get("WB_LAB_DATA", str(FOLDER / "lab_data"))).expanduser().resolve()
FE_SOLVER = FOLDER.parent / "05_nonlinear_solver"
OUTPUTS = HERE / "outputs"                             # the caches of these scripts (git-ignored)


def fesolver_on_path():
    for p in (str(FE_SOLVER), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
