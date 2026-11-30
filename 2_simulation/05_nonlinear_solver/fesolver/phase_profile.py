"""FE_PROFILE=1: the phase profile of a run for the CPU/GPU placement study (24 Nov 2026).

Every phase of the Newton loop (strains, law, internal force, tangent, reduction, factorisation, solve, rovings, norms, Newton control,
recorder, output) gets one record: its calls, the seconds on the side the run uses, the host <-> device copies it needs (seconds and
bytes), and, for every FE_PROFILE_EVERY-th call (default 10), the seconds of the other side's implementation on the same inputs
(the "shadow": a copy of the inputs, its result thrown away, so the run itself is unchanged; its seconds are kept apart and not counted
in the run's own phase times). The placement rule of the study: a phase goes to the GPU only if its GPU time plus the copies it adds is
below its CPU time by enough to matter for the whole run.

With FE_PROFILE unset or 0 every function here returns at once and nothing is recorded: the hooks change no number of a run.

    from . import phase_profile as pp
    t0 = pp.clock()
    ...                                     # the work of the phase on the run's side
    pp.add("strains", "gpu", pp.clock() - t0)
    if pp.shadow_due("strains"):
        t1 = pp.clock(); <the other side on a copy>; pp.shadow("strains", "cpu", pp.clock() - t1)
    pp.transfer("strains", seconds, nbytes)
    pp.write(path)                          # at the end of the run (FE_PROFILE_OUT, else beside the run's meta)
"""
from __future__ import annotations

import json
import os
import time

PHASES = ("strains", "law", "force", "tangent", "reduce", "factor", "solve", "rovings", "norms", "newton", "recorder", "output")


def enabled():
    return os.environ.get("FE_PROFILE", "0") == "1"


def every():
    return max(1, int(os.environ.get("FE_PROFILE_EVERY", "10")))


def clock():
    return time.perf_counter()


_rec = {}
_count = {}
_overhead = [0.0]


def reset():
    _rec.clear()
    _count.clear()
    _overhead[0] = 0.0


def overhead(seconds):
    """The whole seconds of one shadow, its preparation included: taken out of the run's remainder (the Newton control)."""
    if not enabled():
        return
    _overhead[0] += float(seconds)


def _entry(name):
    e = _rec.get(name)
    if e is None:
        e = dict(calls=0, seconds=0.0, side="", transfer_seconds=0.0, transfer_bytes=0, transfers=0,
                 shadow_calls=0, shadow_seconds=0.0, shadow_side="", shadow_run_calls=0, shadow_run_seconds=0.0)
        _rec[name] = e
    return e


def add(name, side, seconds, calls=1):
    """``seconds`` of ``calls`` calls of phase ``name`` on the run's own side ("cpu" or "gpu")."""
    if not enabled():
        return
    e = _entry(name)
    e["calls"] += calls
    e["seconds"] += float(seconds)
    e["side"] = side


def transfer(name, seconds, nbytes):
    """A host <-> device copy that phase ``name`` needs on the GPU side (counted also when the run is on the CPU side, from the
    shadow, so that the GPU cost of the phase is complete)."""
    if not enabled():
        return
    e = _entry(name)
    e["transfer_seconds"] += float(seconds)
    e["transfer_bytes"] += int(nbytes)
    e["transfers"] += 1


def shadow_due(name):
    """True for every FE_PROFILE_EVERY-th call of phase ``name`` (the first call included): time the other side now; never with
    FE_PROFILE_EVERY=0."""
    if not enabled():
        return False
    if os.environ.get("FE_PROFILE_EVERY", "10").strip() == "0":
        return False                     # FE_PROFILE_EVERY=0 (28 Nov 2026): no shadows at all, the run's own side timed only
    k = _count.get(name, 0)
    _count[name] = k + 1
    return k % every() == 0


def shadow(name, side, seconds, run_seconds=None):
    """``seconds`` of the other side's implementation of phase ``name`` on the inputs of one call; ``run_seconds``: the run's own
    seconds of that same call, so the two are compared call by call."""
    if not enabled():
        return
    e = _entry(name)
    e["shadow_calls"] += 1
    e["shadow_seconds"] += float(seconds)
    e["shadow_side"] = side
    if run_seconds is not None:
        e["shadow_run_calls"] += 1
        e["shadow_run_seconds"] += float(run_seconds)


def report():
    """The records with the estimates of the whole run: per phase the run's side, its seconds, and the other side extrapolated from
    the shadowed calls (mean seconds of a shadowed call x the calls of the run)."""
    out = {}
    for name, e in _rec.items():
        r = dict(e)
        if e["shadow_calls"] > 0 and e["calls"] > 0:
            r["other_side_per_call"] = e["shadow_seconds"] / e["shadow_calls"]
            r["other_side_estimate"] = r["other_side_per_call"] * e["calls"]
        if e["shadow_run_calls"] > 0:
            r["run_side_per_call_on_shadowed"] = e["shadow_run_seconds"] / e["shadow_run_calls"]
        if e["calls"] > 0:
            r["run_side_per_call"] = e["seconds"] / e["calls"]
        out[name] = r
    return dict(every=every(), phases=out, shadow_overhead=_overhead[0])


def write(path):
    if not enabled():
        return None
    with open(path, "w") as f:
        json.dump(report(), f, indent=1)
    return path
