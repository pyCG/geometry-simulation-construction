"""The chain end to end on four designs, and the cache: what did not change is not recomputed."""
import json
from pathlib import Path

from conftest import tiny_config
from wbpipe.pipeline import run


def test_all_stages_write_their_outputs(tiny_run):
    out, _ = tiny_run
    d = out / "tiny"
    for f in ("geometry/designs.csv", "solver/results.json", "mdo/surrogate.pkl", "mdo/front.csv", "mdo/metrics.json",
              "web/page.json", "web/index.html", "report/report.tex", "report/fig_front.pdf", "manifest.json"):
        assert (d / f).exists(), f
    m = json.loads((d / "manifest.json").read_text())
    assert set(m["stages"]) == {"geometry", "solver", "mdo", "web", "report"} and m["git"]["commit"] and m["fesolver"]
    res = json.loads((d / "solver" / "results.json").read_text())
    assert all(r["ok"] for r in res), [r.get("error") for r in res]
    assert all(Path(r["fields"], "steps.npz").exists() for r in res)                          # the raw fields of the solver
    assert all((d / "web" / "designs" / f"{r['uid']}.js").exists() for r in res)              # every design on the page


def test_second_run_recomputes_nothing(tiny_run):
    out, _ = tiny_run
    logs = []
    run(tiny_config(), out, log=logs.append)
    assert sum("up to date" in s for s in logs) == 5, logs


def test_changed_mdo_reruns_mdo_and_report_only(tiny_run):
    out, _ = tiny_run
    logs = []
    run(tiny_config(mdo=dict(n_gen=6)), out, log=logs.append)
    up = [s.split(":")[0] for s in logs if "up to date" in s]
    assert up == ["geometry", "solver"], logs
    logs = []
    run(tiny_config(), out, log=logs.append)                   # back: mdo and report again, the FE results stay on disk
    assert [s.split(":")[0] for s in logs if "up to date" in s] == ["geometry", "solver"], logs


def test_new_design_solves_only_the_new_one(tiny_run):
    """One more design in the plan: the solver runs that one, the others come from disk."""
    out, _ = tiny_run
    logs = []
    run(tiny_config(design=dict(n_designs=6)), out, log=logs.append)
    assert any("on disk, 1 to run" in s for s in logs), logs
