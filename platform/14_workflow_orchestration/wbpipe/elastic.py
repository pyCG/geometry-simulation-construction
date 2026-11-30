"""The law "elastic": everything linear in the nonlinear solver (fesolver.nlrun), for a linear DoE (user, 23 Nov 2026: "add the option
to run the DOE with concrete linear, everything linear").

    concrete   fesolver.nonlinear.Elastic(E, nu): linear elastic, isotropic, no cracking, no crushing
    rovings    the same embedded rovings as the M7 runs (the design's bars), linear elastic up to f_ru, then rupture (user, 23 Nov
               2026: "the roving should rupture"), as in the M7 runs
    geometry   small displacements (analysis "geometry": "linear")

The mesh, the supports, the load band and the rovings are those of the M7 campaign, so the two campaigns differ only in the laws.
fesolver is not edited (its source hash keys every result of the running M7 campaign): the law is put in while a run lasts, the
way wbpipe.solver._recording wraps fesolver.nonlinear.solve.

A run has two parts (wbpipe.solver.run_design):
1. two linear steps (1 and 2 mm). Up to the first rupture everything is linear, so they give exactly
    k      the stiffness, the slope of the force over the deflection between the two steps [kN/mm]
    F_cr   the force at which the largest principal strain of any integration point reaches f_t / E, the first crack of the
           linear model [kN]; w_cr its deflection [mm]. The strains of every point are affine in the load factor (self-weight
           plus the imposed deflection), so two steps define them at every load and F_cr is found by bisection, not by sampling.
    F_ru   the force at which the first roving piece reaches f_ru / E_r [kN]; w_ru its deflection (first_rupture)
2. the run past the rupture (post_schedule): one step to PRE_SHARE w_ru, then POST_STEPS equal steps to POST_FACTOR w_ru, the
   rovings breaking as in the M7 runs, ended when the force in equilibrium falls below stop_drop of its peak: F_max, w at F_max,
   the pieces broken.
The principal strains use the closed-form 3 x 3 eigenvalues of fesolver.eig3 (NVIDIA plan D4) instead of numpy's eigh.
"""
from __future__ import annotations

import contextlib

import numpy as np

#: the run past the first rupture: one step to 0.95 w_ru (everything is linear up to there, so the steps before it would only
#: repeat the linear solution: 19 of 30 steps saved, NVIDIA plan rule "the gains are in the algorithms"), then POST_STEPS equal steps
#: to POST_FACTOR times w_ru: 0.05 w_ru each, the resolution of the 30 equal steps of before past the rupture
POST_STEPS = 10
POST_FACTOR = 1.5
PRE_SHARE = 0.95                       # at 0.999 the one large step broke 4 pieces early (an iterate overshoots, ruptures are final); 0.95 none


@contextlib.contextmanager
def elastic_law():
    """While the block runs, fesolver.nlrun.laws_of answers the law "elastic" with a linear elastic concrete; the laws "c2"
    and "m7" go to the original function unchanged."""
    import fesolver.nlrun as nlr
    from fesolver import nonlinear as nl
    original = nlr.laws_of

    def laws_of(an, X, tets, tick=lambda p, m: None, element=None):
        if an["law"] != "elastic":
            return original(an, X, tets, tick, element=element)
        E = float(an["E"])
        nu = float(an.get("nu", 0.2))
        f_c = float(an["f_c"])
        eps_c1 = f_c / E                     # the strain at which the linear stress reaches f_c: the reference of eta_c in the records
        return nl.Elastic(E, nu), eps_c1

    nlr.laws_of = laws_of
    try:
        yield
    finally:
        nlr.laws_of = original


def principal_max(e: np.ndarray) -> np.ndarray:
    """The largest principal strain of every point; e (n, 6) in Voigt order xx, yy, zz, yz, xz, xy with engineering shear.
    Closed-form eigenvalues (fesolver.eig3, plan D4; Jacobi where two eigenvalues are close)."""
    from .paths import add_thesis_packages
    add_thesis_packages()
    from fesolver import eig3
    M = np.empty((len(e), 3, 3))
    M[:, 0, 0] = e[:, 0]
    M[:, 1, 1] = e[:, 1]
    M[:, 2, 2] = e[:, 2]
    M[:, 1, 2] = M[:, 2, 1] = 0.5 * e[:, 3]
    M[:, 0, 2] = M[:, 2, 0] = 0.5 * e[:, 4]
    M[:, 0, 1] = M[:, 1, 0] = 0.5 * e[:, 5]
    return eig3.eigvalsh(M)[:, 2]


def first_cracking(w: list, F_kN: list, strains: list, f_t: float, E: float) -> dict:
    """k, F_cr and w_cr of a linear run from its two steps: w and F_kN of each step, strains = the strains (n, 6) of the integration
    points at each step. At the load factor t (t = 0 at step 1, t = 1 at step 2) every point has the strain e_1 + t (e_2 - e_1)."""
    w1, w2 = float(w[0]), float(w[1])
    F1, F2 = float(F_kN[0]), float(F_kN[1])
    e1, e2 = np.asarray(strains[0], float), np.asarray(strains[1], float)
    k = (F2 - F1) / (w2 - w1)
    eps_t = f_t / E

    def largest(t):
        return float(principal_max(e1 + t * (e2 - e1)).max())

    # the largest principal strain over all points is convex in t (a maximum of convex functions), so from the self-weight state
    # (w = 0) it crosses eps_t once as the load grows; bracket that crossing, then bisect
    lo = -w1 / (w2 - w1)                                   # t of w = 0: the self-weight alone
    if largest(lo) >= eps_t:
        return dict(k_kN_mm=k, F_cr_kN=float("nan"), w_cr_mm=0.0, eps_1_max_step2=largest(1.0),
                    note="the self-weight alone reaches f_t / E")
    hi = 1.0
    while largest(hi) < eps_t and hi < 1e6:
        hi = 2.0 * hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if largest(mid) < eps_t:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    w_cr = w1 + t * (w2 - w1)
    F_cr = F1 + t * (F2 - F1)
    return dict(k_kN_mm=k, F_cr_kN=F_cr, w_cr_mm=w_cr, eps_1_max_step2=largest(1.0))


def first_rupture(w: list, F_kN: list, roving_strains: list, f_ru: float, E_r: float) -> dict:
    """w_ru and F_ru of the first roving rupture from the two linear steps: roving_strains = the axial strain of every piece at each
    step. Every piece strain is affine in the load factor t, e_1 + t (e_2 - e_1); the first piece to reach f_ru / E_r decides."""
    w1, w2 = float(w[0]), float(w[1])
    F1, F2 = float(F_kN[0]), float(F_kN[1])
    e1 = np.asarray(roving_strains[0], float)
    e2 = np.asarray(roving_strains[1], float)
    eps_ru = f_ru / E_r
    growing = (e2 - e1) > 0.0                       # pieces stretched further by the load; the others never reach f_ru
    if not growing.any():
        return dict(w_ru_mm=float("nan"), F_ru_kN=float("nan"), piece=-1)
    t_each = (eps_ru - e1[growing]) / (e2[growing] - e1[growing])
    i = int(np.argmin(t_each))
    t = float(t_each[i])
    return dict(w_ru_mm=w1 + t * (w2 - w1), F_ru_kN=F1 + t * (F2 - F1), piece=int(np.flatnonzero(growing)[i]))


def post_schedule(w_ru: float) -> tuple[float, list]:
    """The imposed deflection of the run past the rupture and its load steps (fesolver.nlrun analysis "load_steps"): one step to
    PRE_SHARE w_ru, then POST_STEPS equal steps to POST_FACTOR w_ru."""
    w_end = POST_FACTOR * w_ru
    steps = [dict(end=PRE_SHARE / POST_FACTOR, substeps=1), dict(end=1.0, substeps=POST_STEPS)]
    return w_end, steps
