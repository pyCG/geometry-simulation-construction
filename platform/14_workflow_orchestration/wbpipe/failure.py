"""The failure mode of a nonlinear run: what ends the load-carrying capacity at the peak of F-w.

The solver records at every step the largest compressive strain eps_c and the largest roving strain eps_r (fesolver.nlrun
curve) and the number of broken roving pieces. Two limits follow:
  crushing  eta_c = eps_c / eps_c1 >= 1: the compressive strain passes the peak strain eps_c1 of the law (the crushing limit
            of both laws, nlrun.laws_of) somewhere in the module;
  rupture   a roving piece breaks (its strain passes f_ru / E_r; u_r = sigma_r,max / f_ru reaches 1).
The mode at the peak (the largest force of a step in equilibrium):
  roving rupture      the first piece breaks at or before the step after the peak;
  concrete crushing   the force falls after its peak, eta_c >= 1 there, and no roving has broken by then;
  no failure          the force still rises at the last step: neither limit has ended the capacity up to the imposed w (the
                      run gives a lower bound); the onset of crushing and the share of f_ru are reported.
"""
from __future__ import annotations

import numpy as np

CONVERGED = 0.10


def converged(r: dict) -> tuple[dict, list[int]]:
    """The result with only its steps in equilibrium (residual <= 10 %), and their indices into the raw fields: the steps
    without equilibrium hold no physical force (the solver keeps its best iterate), so no view shows them."""
    c = r.get("curve")
    if not c:
        return r, [0]
    idx = [i for i, v in enumerate(c["resid"]) if v <= CONVERGED]
    pick = lambda a: [a[i] for i in idx]                               # noqa: E731
    out = dict(r, curve={k: pick(v) for k, v in c.items() if isinstance(v, list) and len(v) == len(c["resid"])})
    if r.get("limits"):
        L = r["limits"]
        out["limits"] = dict(L, **{k: pick(L[k]) for k in ("eta_c", "u_r", "broken") if k in L})
    return out, idx


def classify(r: dict) -> dict:
    raw = r.get("curve") or {}
    lost = bool(raw) and len(raw["resid"]) > 0 and raw["resid"][-1] > CONVERGED   # the run ends in steps without equilibrium: the solver finds none
    r, _ = converged(r)
    c, L = r.get("curve"), r.get("limits")
    if not c or not L or not c["F_kN"]:
        return dict(mode="n/a", label="linear run (first cracking)" if r.get("law") == "linear" else "no limits recorded")
    F = np.asarray(c["F_kN"]); w = c["w"]
    eta, ur, br = np.asarray(L["eta_c"]), np.asarray(L["u_r"]), np.asarray(L["broken"])
    pk, last = int(np.argmax(F)), len(F) - 1
    first = lambda m: int(np.argmax(m)) if m.any() else None          # noqa: E731
    s_cr, s_ru = first(eta >= 1.0), first(br > 0)
    falls = pk < last and F[pk + 1:].max(initial=-np.inf) < F[pk]
    out = dict(peak_step=pk + 1, F_peak=float(F[pk]), w_peak=float(w[pk]), eta_c_peak=float(eta[pk]), u_r_peak=float(ur[pk]),
               crush_step=None if s_cr is None else s_cr + 1, rupture_step=None if s_ru is None else s_ru + 1,
               crush_w=None if s_cr is None else float(w[s_cr]), rupture_w=None if s_ru is None else float(w[s_ru]))
    crush = f"crushing began at w = {w[s_cr]:.1f} mm" if s_cr is not None else "no crushing (eta_c < 1)"
    if pk == last and not lost:                              # the force still rises at the last step, in equilibrium: nothing has ended the capacity
        broke = f"; {int(br[last])} roving pieces broken from w = {w[s_ru]:.1f} mm" if s_ru is not None else ""
        out.update(mode="none", label=f"no failure up to w = {w[last]:.1f} mm: {crush}, rovings at {100 * ur[last]:.0f} % of f_ru{broke}")
    elif s_ru is not None and s_ru <= pk + 1:
        out.update(mode="rupture", label=f"roving rupture: first piece broken at w = {w[s_ru]:.1f} mm, peak {F[pk]:.2f} kN at w = {w[pk]:.1f} mm")
    elif falls or lost:                                      # failed: the force fell, or the solver found no equilibrium past the last state
        at = last if lost and not falls else pk
        if ur[at] >= 0.99:
            out.update(mode="rupture", label=f"roving rupture: the rovings reach f_ru ({100 * ur[at]:.0f} %) and no equilibrium is found past w = {w[last]:.1f} mm; "
                                             f"peak {F[pk]:.2f} kN at w = {w[pk]:.1f} mm; {crush}")
        elif eta[at] >= 1.0:
            out.update(mode="crushing", label=f"concrete crushing (eta_c = {eta[at]:.2f}): no equilibrium past w = {w[last]:.1f} mm, peak {F[pk]:.2f} kN at w = {w[pk]:.1f} mm")
        else:
            out.update(mode="none", label=f"the solver finds no equilibrium past w = {w[last]:.1f} mm with neither limit reached (rovings at {100 * ur[at]:.0f} % of f_ru, eta_c = {eta[at]:.2f})")
    else:
        out.update(mode="none", label=f"no failure up to w = {w[last]:.1f} mm: {crush}, rovings at {100 * ur[last]:.0f} % of f_ru")
    return out


def breaks_next(broken, idx) -> list[int]:
    """The roving pieces that break in the first step after the last one in equilibrium (the run ends there: the solver finds
    no equilibrium once they break). The page holds the steps in equilibrium only, so without them a run that ends by the
    rupture of its rovings shows no broken piece; with them the failure view draws where the rovings rupture."""
    broken = np.asarray(broken); idx = list(idx)
    if not len(idx) or idx[-1] + 1 >= len(broken):
        return []
    a, b = broken[idx[-1]].reshape(-1), broken[idx[-1] + 1].reshape(-1)
    return [int(j) for j in np.flatnonzero((b > 0) & (a == 0))]
