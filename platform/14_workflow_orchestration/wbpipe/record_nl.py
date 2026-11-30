"""The nonlinear runner the pre-processing page of the production app starts (fesolver.server ``nl_module``): the run as
fesolver.nlrun makes it, through the step recorder, so the page of the run gets its rovings, cracks and interface.

    python -m wbpipe.record_nl <name>_nl_input.json --out ../10_Modeling/simulations
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # wbpipe, when started from 10_Modeling
from wbpipe.paths import add_thesis_packages                           # noqa: E402

add_thesis_packages()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wbpipe.record_nl")
    ap.add_argument("case"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from wbpipe.solver import record_case
    print("recorded:", record_case(a.case, a.out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
