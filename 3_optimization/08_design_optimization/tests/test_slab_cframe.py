"""The slab comparison in the cframe AppFrame: the registry imports, the runs carry names, every figure of every node draws with ink."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("cframe")


def test_registry():
    from slab_cframe.registry import PARTS
    assert [c.key for p in PARTS for c in p.chapters] == ["1-1", "2-1", "3-1", "3-2"]


def test_front_is_non_dominated():
    from slab_cframe.nodes import front
    x, y = np.array([1.0, 2.0, 3.0, 1.5, 4.0]), np.array([5.0, 3.0, 1.0, 4.0, 0.5])
    ok = np.array([True, True, True, True, False])
    assert list(front(x, y, ok)) == [0, 3, 1, 2]


def test_figures_of_a_run_draw():
    import slab_app as app
    from slab_cframe import nodes
    choices = nodes.run_choices()
    assert choices and all(n for n, _ in choices)
    rid = dict((i, i) for _, i in choices).get(nodes.DEFAULT_RUN, choices[0][1])
    init = nodes.open_run(rid)
    best = init["best"]["decision"]
    for x in ("w_qp", "cost", "M_R"):
        fig = nodes.designs_figure(init, x, "gwp", False, best)
        assert fig.layout.paper_bgcolor == "#ffffff" and fig.layout.font.color == "#111111"
    d = app.design({"i": best})
    rc = app.rc_case({})
    for fig in (nodes.mk_figure(d["info"], rc), nodes.span_figure(app.span_of({"i": best})), nodes.rc_figure(rc, "M-k"),
                nodes.rc_figure(rc, "load against deflection")):
        assert fig.layout.font.color == "#111111" and len(fig.data) >= 1
