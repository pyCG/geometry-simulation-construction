import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]                          # platform/14_workflow_orchestration
REPO = ROOT.parents[1]                                              # the repository root (config/smoke.yaml)
sys.path.insert(0, str(ROOT))

from wbpipe.config import PipelineConfig  # noqa: E402


def tiny_config(**over):
    """Four designs, linear solver, coarse mesh, no PDF: the whole chain in about 20 s."""
    data = dict(name="tiny", design=dict(a=dict(lo=100, hi=160), b=dict(lo=280, hi=380), gamma=dict(lo=0.48, hi=0.60), n_designs=5, seed=3),
                solver=dict(law="linear", mesh_size=40.0, processes=3), mdo=dict(folds=4, pop_size=12, n_gen=5), report=dict(build_pdf=False))
    for k, v in over.items():
        data[k] = {**data.get(k, {}), **v} if isinstance(v, dict) else v
    return PipelineConfig.model_validate(data)


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory):
    from wbpipe.pipeline import run
    out = tmp_path_factory.mktemp("runs")
    logs = []
    run(tiny_config(), out, log=logs.append)
    return out, logs
