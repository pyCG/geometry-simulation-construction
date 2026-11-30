import os
import sys
from pathlib import Path

# Public repository: the waterbomb package of stage 01 comes first on the path, also for the processes the tests start
# (pipeline workers, the engine, a real kernel), so no other installed copy of the package is picked up.
_GEOMETRY = Path(__file__).resolve().parents[3] / "1_geometry" / "01_differentiable_geometry"
_STAGE = Path(__file__).resolve().parents[1]
for _p in (str(_STAGE), str(_GEOMETRY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ["PYTHONPATH"] = os.pathsep.join([str(_GEOMETRY), str(_STAGE)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
