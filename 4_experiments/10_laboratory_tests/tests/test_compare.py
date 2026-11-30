"""The comparison of the runs with the load tests (scripts/m7_vs_tests.py, scripts/pu_steps.py) on a run of known numbers: the quarter
times its symmetry factor, converged steps by the run's own tolerance, the peak over the converged steps only, the beam link of the
models (m = F L / (4 b) at the same kappa or theta). With the laboratory data, the module tests FOLD-S-24 as recorded in the PhD."""
import json

import numpy as np
import pytest

import m7_vs_tests as mv
import pu_steps as ps
from conftest import LAB, MODULE_TESTS, needs_lab

W = np.arange(1.0, 13.0)                                            # 12 steps of 1 mm
F_Q = 1000.0 * np.minimum(W, 6.0) - 300.0 * np.maximum(W - 6.0, 0.0)  # N, the quarter: rises to 6 mm, then softens
RESID = np.full(12, 0.01); RESID[[3, 10, 11]] = 0.2                 # step 4 without equilibrium (later ones have it), the last two too


def _meta(tol=0.05):
    return dict(case=dict(symmetry=dict(x=0.0, y=0.0, factor=4), analysis=dict(tol=tol)), analysis=dict(tol=tol), seconds=42.0,
                stop_reason="end", curve=dict(w=W.tolist(), F=F_Q.tolist(), resid=RESID.tolist(), iters=[3] * 12))


def test_run_curve_scales_the_quarter_and_marks_the_converged_steps(tmp_path, monkeypatch):
    (tmp_path / "simulations").mkdir(); (tmp_path / "simulations" / "q_nl_meta.json").write_text(json.dumps(_meta()))
    monkeypatch.setattr(mv, "ROOT", tmp_path)
    r = mv.run_curve("q")
    assert np.allclose(r["F"], 4 * F_Q / 1e3) and r["conv"].tolist() == (RESID <= 0.05).tolist() and r["tol"] == 0.05
    s = mv.summary_run(r)
    assert s["F_peak"] == pytest.approx(24.0) and s["w_peak"] == 6.0                     # 4 x 6 kN at 6 mm
    assert s["first_unconverged_w"] == 4.0 and s["converged_up_to_w"] == 3.0 and s["last_converged_w"] == 10.0
    assert s["converged_steps"] == 9 and s["steps"] == 12 and s["iterations"] == 36
    assert s["F_at"]["5.6"] == pytest.approx(4 * 5.6) and s["F_at"]["12.0"] is None       # past the last converged step: no value


def test_summary_of_a_test_takes_the_secant_at_half_a_millimetre():
    w = np.linspace(0.0, 10.0, 101); F = 1e3 * (20.0 * w / (1.0 + w))                  # kN -> N
    s = mv.summary_ref(w, F)
    assert s["k0"] == pytest.approx(20.0 / 1.5) and s["F_peak"] == pytest.approx(200.0 / 11.0) and s["w_peak"] == 10.0 and s["w_max"] == 10.0


def test_pu_curve_trims_and_takes_the_peak_over_converged_steps():
    w, F, ok = ps.curve(_meta(), with_ok=True)
    assert w[0] == 0.0 and F[0] == 0.0 and 4.0 not in w                                 # the unconverged step 4 is dropped (a converged one follows)
    assert ok.tolist() == [True] * 10 + [False, False]                                   # the last two stay, open dots
    F_max, w_at, w_last = ps.peak(_meta())
    assert F_max == pytest.approx(4 * 6000.0) and w_at == 6.0 and w_last == 10.0


def test_beam_link_predicts_the_assembly_from_the_module(monkeypatch):
    m = _meta(); monkeypatch.setattr(ps, "best_run", lambda key, law, gpu="H100": ("run", m))
    (_, _, L_m, b_m, _), (_, _, L_q, b_q, _) = ps.MODELS["module"], ps.MODELS["quarter"]
    w0, F0 = ps.curve(m)
    for how, sw in (("kappa", (L_q / L_m) ** 2), ("theta", L_q / L_m)):
        w, F = ps.predict_assembly("module", "Cem2", how)
        assert np.allclose(w, sw * w0) and np.allclose(F, F0 * (b_q / L_q) / (b_m / L_m))


def test_times_are_written_0h00m00s():
    assert ps.hms(0) == "0h00m00s" and ps.hms(3725.4) == "1h02m05s"


@needs_lab
def test_module_tests_of_record(monkeypatch):
    """The three module tests FOLD-S-24 read by fesolver.curves.references, against the record of the PhD
    (10_Modeling/outputs/sensitivity/m7_vs_tests.json in WB_LAB_DATA; no test values in this repository)."""
    import wb10_module
    monkeypatch.setattr(wb10_module, "TESTS", MODULE_TESTS)
    from fesolver.curves import references
    rec = json.loads((LAB / "10_Modeling" / "outputs" / "sensitivity" / "m7_vs_tests.json").read_text())["references"]
    got = {q["label"]: mv.summary_ref(q["w"], q["F"]) for q in references("wb10_module") if q.get("source") == "test"}
    assert len(got) == 3 and all(got[k] == rec[k] for k in got)
