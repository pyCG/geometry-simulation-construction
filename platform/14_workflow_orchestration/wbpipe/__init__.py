"""wbpipe: the production pipeline of the PhD, Geometry -> Solver -> MDO -> Reports.

One configuration file declares a run (design space, solver, optimisation, report). Every stage reads the outputs of the
stage before, writes its own into ``runs/<run>/<stage>/`` and a stamp with the hash of everything it depends on, so a
second call reruns only what changed (``--recalculate`` forces a stage). The stages wrap the packages of the thesis and
change none of them: ``waterbomb`` (01) for the geometry, ``fesolver`` (10_Modeling) for the simulation, the closed forms
of 12_MDO for GWP and cost.
"""
__version__ = "0.1.0"
