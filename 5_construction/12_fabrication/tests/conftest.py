import sys
from pathlib import Path

# Public repository: the waterbomb package of stage 01 first on the path (no other installed copy is picked up), then
# the scripts of this folder, which import each other by name as in the notebooks.
_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[1] / "scripts", _HERE.parents[3] / "1_geometry" / "01_differentiable_geometry"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
