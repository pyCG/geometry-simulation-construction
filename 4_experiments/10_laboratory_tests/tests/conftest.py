import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SOLVER = HERE.parents[2] / "2_simulation" / "05_nonlinear_solver"
for p in (str(SOLVER / "outputs"), str(SOLVER), str(HERE.parent / "scripts")):    # fesolver of stage 05, the comparison scripts
    if p not in sys.path:
        sys.path.insert(0, p)

# Public repository: the load tests of the modules and assemblies are not published. WB_LAB_DATA is a folder laid out as the
# PhD folder that holds them (the module tests FOLD-S-24 under 90_Papers/01_JP_Design/nc_review/module_tests).
LAB = Path(os.environ.get("WB_LAB_DATA", str(HERE.parent / "lab_data"))).expanduser()
MODULE_TESTS = LAB / "90_Papers" / "01_JP_Design" / "nc_review" / "module_tests"
needs_lab = pytest.mark.skipif(not MODULE_TESTS.is_dir(), reason="needs laboratory data that is not published")
