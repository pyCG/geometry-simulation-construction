"""The design sensitivities in the solver stage (solver.sensitivity, user 29 Nov 2026: "it should be already integrated in the
workflow"): with the switch on, run_design adds the record of fesolver.sensitivity.design_sensitivity to the design's result;
off, it is not called. The FE run and the sensitivity study are replaced by stubs (no FE run on the Mac in a test); the study
itself is checked in 10_Modeling (tests/test_sensitivity.py, outputs/sensitivity/)."""
import json
from pathlib import Path

from wbpipe.config import Solver
from wbpipe.paths import add_thesis_packages
from wbpipe.design import REFERENCE, Design

add_thesis_packages()                                    # fesolver from 10_Modeling
WB20 = Design(**REFERENCE, e_x=40.0, e_y=20.0, h=15.0)


def _stub_run(case, work, verbose=False):
    n = 3
    m = dict(curve=dict(w=[1.0, 2.0, 3.0], F=[1000.0, 1500.0, 1200.0], resid=[0.01, 0.02, 0.03], eps_c=[0.0] * n, eps_r=[0.0] * n, broken=[0] * n),
             eps_c1=0.002, analysis=dict(case["analysis"]), nodes=10, tets=1, done=True)
    Path(work, f"{case['name']}_nl_meta.json").write_text(json.dumps(m))
    return case["name"]


def test_switch_on_adds_the_record(monkeypatch, tmp_path):
    import fesolver.nlrun as nlrun
    import fesolver.sensitivity as sn
    from wbpipe.solver import run_design
    seen = {}

    def stub_sens(case, meta, params, method, delta, delta_flat, half, work):
        seen.update(params=params, method=method, delta=delta, peak=max(meta["curve"]["F"]))
        return dict(method=method, Q0=dict(k=1.0), params={p: dict(S=dict(k=0.5)) for p in params})
    monkeypatch.setattr(nlrun, "run_nl", _stub_run)
    monkeypatch.setattr(sn, "design_sensitivity", stub_sens)
    on = Solver(law="c2", fields=False, sensitivity=dict(method="ddm", params=["b", "h"]))
    r = run_design(WB20, on, str(tmp_path))
    assert r["ok"], r.get("error")
    assert r["sensitivity"]["params"].keys() == {"b", "h"} and seen == dict(params=["b", "h"], method="ddm", delta=0.01, peak=1500.0)
    seen.clear()
    r = run_design(WB20, Solver(law="c2", fields=False), str(tmp_path))
    assert r["ok"] and "sensitivity" not in r and not seen
