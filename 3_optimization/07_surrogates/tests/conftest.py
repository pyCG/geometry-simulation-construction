import sys
from pathlib import Path

import importlib.util

import pytest

ML = Path(__file__).resolve().parents[1]
if str(ML) not in sys.path:
    sys.path.insert(0, str(ML))

# Public repository: the networks need PyTorch; without it the tests of the models and the devices are not collected
# (the data tests need numpy and scipy only).
collect_ignore = [] if importlib.util.find_spec("torch") else ["test_models.py", "test_device.py"]

from mlsurr.paths import RUNS  # noqa: E402

RUN = "pilot_m7"
UID = "93bf65ec7c"                      # WB2.0


@pytest.fixture(scope="session")
def record():
    if not (RUNS / RUN / "solver" / "fields" / UID).exists():
        pytest.skip("needs the M7 fields of the wbpipe run pilot_m7 (3 GB of FE output, not published)")
    from mlsurr import fe_data as fd
    return fd.load_design(RUN, UID, log=lambda *a, **k: None)


@pytest.fixture(scope="session")
def records():
    if not (RUNS / RUN / "solver" / "fields").exists():
        pytest.skip("needs the M7 fields of the wbpipe run pilot_m7 (3 GB of FE output, not published)")
    from mlsurr import fe_data as fd
    return fd.load_run(RUN, log=lambda *a, **k: None)


@pytest.fixture(scope="session")
def grid(records):
    from mlsurr import grid as gr
    return gr.campaign_grid(records)
