import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outputs"))     # the calibration scripts of this stage
import _paths  # noqa: E402  the solver of stage 05 and the laboratory data

# Public repository: the coupon tests (curves of the testing machine) are not published. Set WB_LAB_DATA to a folder that
# holds them (layout in outputs/_paths.py) and these tests run too.
needs_lab = pytest.mark.skipif(not _paths.have_lab(), reason="needs laboratory data that is not published")
