"""
slab_section - the M-k tool of the slab comparison; it lives in fesolver/moment_curvature.py of stage 05
(2_simulation/05_nonlinear_solver). At y_0 = 0 the cut holds module E alone, the neighbours start at y = e_y, and no
bolted interface lies in it, so it is the reference section at mid-span. One period of the section per width 2 S_x, independent
of n_x, one-way and statically determinate over the span L = 2 n_y S_y (Spartali 2024, Eqs. 3.39-3.45): M_R per width = M_R / (2 S_x).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "2_simulation", "05_nonlinear_solver"))   # fesolver, stage 05
from fesolver.moment_curvature import DECK, LC3, Section, beam_deflection, folded, periods, rectangle, solids_of  # noqa: E402,F401


_solids_of = solids_of
_SOLIDS = {}


def solids_of(design, n_l=1, kind="TMSE"):
    """fesolver solids_of, kept per geometry: the searches evaluate one geometry with several reinforcements (n_E, A_f, s_F), and the
    module build takes about a quarter of a second. The solids are only read downstream. At most 64 kept."""
    key = (tuple(round(float(design[k]), 9) for k in ("a", "b", "e_x", "e_y", "gamma", "h")), round(float(design.get("c") or 0.0), 9), int(n_l), kind)
    if key not in _SOLIDS:
        if len(_SOLIDS) >= 64:
            _SOLIDS.pop(next(iter(_SOLIDS)))
        _SOLIDS[key] = _solids_of(design, n_l, kind)
    return _SOLIDS[key]
