"""Where the calibration scripts find the solver and the laboratory data (public repository, 29 Nov 2026).

In the PhD these scripts sat in 10_Modeling/outputs/ next to the fesolver package; here the solver is stage 05 and the
laboratory data is not published, so every path the scripts take outside their own folder comes from this file.

SOLVER   2_simulation/05_nonlinear_solver: the fesolver package and outputs/module_calibration.py (the M7 constants)
LEGACY   legacy/ of this stage: the earlier coupon FE (damage.py, fea_steps.py) that run_bending.py builds the coupons with
LAB      the laboratory data, not published, from the environment variable WB_LAB_DATA: a folder laid out as the PhD folder,
           10_Modeling/calibration/WB2.0-LC3/          the coupon project: project.json and tests/tension, tests/bending
           10_Modeling/outputs/reference_curves.json  the curves of the coupon tests (and the reference module)
           04_Materials/WB2.0/Rohdaten/                the exports of the testing machine
         without it every step that reads a test stops with the name of the missing file.
ATENA    the ATENA decks of the module study, not published: WB_ATENA_DATA (12_MDO/input/FLAT_MODULE_runs/ATENA_input_files).
The caches of the runs stay next to the scripts in outputs/, as in the PhD (git-ignored by the .gitignore of this stage)."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                      # outputs/
STAGE = HERE.parent                                         # 2_simulation/03_material_calibration
SOLVER = STAGE.parent / "05_nonlinear_solver"
LEGACY = STAGE / "legacy"
LAB = Path(os.environ.get("WB_LAB_DATA", str(STAGE / "lab_data"))).expanduser().resolve()
ATENA = Path(os.environ.get("WB_ATENA_DATA", str(STAGE / "atena_data"))).expanduser().resolve()

PROJECT = LAB / "10_Modeling" / "calibration" / "WB2.0-LC3"   # the coupon project of the calibration
REFERENCE = LAB / "10_Modeling" / "outputs" / "reference_curves.json"


def have_lab():
    """True when the laboratory data is there (WB_LAB_DATA set to a folder with the coupon project and the test curves)."""
    return PROJECT.is_dir() and REFERENCE.is_file()


for _p in (str(SOLVER / "outputs"), str(SOLVER), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
