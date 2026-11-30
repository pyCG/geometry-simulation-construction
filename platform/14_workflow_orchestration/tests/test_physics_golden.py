"""Golden physics: the solver must keep giving the known answer for the reference design. A change of fesolver that moves
it fails CI before any campaign runs on it."""
import pytest

from wbpipe.config import Solver
from wbpipe.design import REFERENCE, Design
from wbpipe.solver import run_design

WB20 = Design(**REFERENCE, e_x=40.0, e_y=20.0, h=15.0)


def test_wb20_linear_first_cracking_load(tmp_path):
    """Linear elastic, l_e 22.5 mm (the deck's mesh): F_cr = 0.399 kN on the swept TET10 mesh since 2026-11-27 (user: "Remove Gmsh,
    we will not use it"); 0.580 kN on Gmsh's mesh on 2026-11-18 (fesolver 6e0f26e0). F_cr is the load at which the largest principal
    stress reaches f_ct: a peak at a stress concentration, so it follows the mesh (-31 % with the mesher)."""
    r = run_design(WB20, Solver(law="linear", mesh_size=22.5), str(tmp_path))
    assert r["ok"], r.get("error")
    assert r["F_kN"] == pytest.approx(0.3989, rel=0.01)


@pytest.mark.slow
def test_wb20_m7_force_at_18mm(tmp_path):
    """M7 with the embedded rovings, l_e 22.5 mm, 30 steps to 18 mm: F = 9.375 kN at w 18 mm on the swept TET10 mesh since
    2026-11-27 (8.903 kN on Gmsh's mesh: preset run of 2026-11-16 and the pilot of 2026-11-18; +5.3 % with the mesher).
    About 3 min: python -m pytest -m slow."""
    r = run_design(WB20, Solver(law="m7", mesh_size=22.5, n_steps=30, w_imposed=18.0), str(tmp_path / "work"), threads=4,
                   fields_dir=str(tmp_path / "fields"))
    assert r["ok"], r.get("error")
    assert r["F_kN"] == pytest.approx(9.375, rel=0.01)
    # the rovings recorded from the step hook: the largest strain of the unbroken pieces is the solver's own eps_r
    import json
    import numpy as np
    R = np.load(tmp_path / "fields" / "rovings.npz")
    c = json.loads((tmp_path / "work" / f"design_{WB20.uid}_nl_meta.json").read_text())["curve"]
    rec = [R["eps"][i][R["broken"][i] == 0].max() for i in range(len(c["eps_r"]))]
    assert np.allclose(rec, 1e3 * np.asarray(c["eps_r"]), rtol=1e-5)
