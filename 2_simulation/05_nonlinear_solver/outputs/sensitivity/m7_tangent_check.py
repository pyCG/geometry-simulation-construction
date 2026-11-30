"""Point check of the forward-mode consistent tangent of M7 (fesolver/m7_tangent.py) against central finite differences of the same
implicit update (iteration 2, criterion #7 with M7; user, 29 Nov 2026: "focus on the M7").

States: each point is driven through a committed strain path with microplane.response_m7 (one call per step, the history committed),
then the update of one more step to the strain e is differentiated at e: D_ad = m7_tangent.tangent_m7(e, state) against
D_fd[:, j] = (sigma(e + h e_j) - sigma(e - h e_j)) / (2 h) of the compiled update fe_kernels.m7_core (the one the runs use) and of the
NumPy reference path. The error of a point: max_ij |D_ad - D_fd| / max_ij |D_fd|. A point whose FD itself changes between h and h/10 by
more than 1e-7 relative sits within h of a branch switch of one of its 37 planes (the update is not differentiable there): it is
recorded as a switch point and compared with the one-sided differences (forward and backward), the AD tangent being the derivative of
the branch the update takes at e.

    ../../Parametrization/bin/python outputs/sensitivity/m7_tangent_check.py      # -> outputs/sensitivity/m7_tangent_check.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from fesolver import fe_kernels as fk            # noqa: E402
from fesolver import microplane as mpl          # noqa: E402
from fesolver import m7_tangent as mt           # noqa: E402

# the M7 constants nlrun.laws_of gives the WB1.0 concrete (E 24000, f_t 2.03, f_c 68.2, G_F 0.142) at the band 18.0 mm (the mean band
# of the WB1.0 module quarter, one Hex27 layer): outputs/material_equivalence.json, key m7_24000.0_2.0300_68.20_0.14200_h18.0
FIT = dict(k1=0.0007857244663507833, c17=0.18186695310964002, h0=10.848217930842281)
H_BAND = 18.0


def material():
    return mpl.M7(E=24000.0, nu=0.2, fc=68.2, **FIT)


def drive(mat, path, h=H_BAND):
    st = mpl.new_state_m7(1); hh = np.array([h])
    for e in path:
        _, _, st = mpl.response_m7(np.asarray(e, float)[None], st, mat, hh, want_D=False)
    return st


def sig_of(mat, e, st, h=H_BAND, fast=True):
    old = fk.FAST; fk.FAST = fast
    try:
        return mpl.response_m7(np.asarray(e, float)[None], st, mat, np.array([h]), want_D=False)[0][0]
    finally:
        fk.FAST = old


def fd(mat, e, st, h_fd, fast=True, side=0):
    D = np.empty((6, 6))
    for j in range(6):
        ep = np.array(e, float); em = np.array(e, float)
        if side >= 0:
            ep[j] += h_fd
        if side <= 0:
            em[j] -= h_fd
        D[:, j] = (sig_of(mat, ep, st, fast=fast) - sig_of(mat, em, st, fast=fast)) / (h_fd * (2 if side == 0 else 1))
    return D


def rel(A, B):
    return float(np.abs(A - B).max() / max(np.abs(B).max(), 1e-30))


def ramp(e_end, n, e_start=None):
    e_start = np.zeros(6) if e_start is None else np.asarray(e_start, float)
    return [e_start + (np.asarray(e_end, float) - e_start) * (k + 1) / n for k in range(n)]


def states(rng, n_var):
    """(name, committed path, evaluation strain) for every state of criterion #7; n_var random variants each."""
    out = []
    lat = lambda a: np.array([a, -0.2 * a, -0.2 * a, 0.0, 0.0, 0.0])          # noqa: E731  uniaxial-like strain
    for k in range(n_var):
        d = rng.normal(size=6) * 1e-6                                          # a small random direction of the last step
        # elastic: well below the peak (macroscopic f_t at ~8.5e-5)
        e = rng.normal(size=6) * 1.5e-5
        out.append(("elastic", ramp(e * 0.5, 2), e))
        # tensile softening, loading: committed past the peak, the step goes further
        a = rng.uniform(2e-4, 2e-3)
        out.append(("tension_softening", ramp(lat(a), 8), lat(a * 1.05) + d))
        # the same without the random part: planes with exactly zero shear strain (the axes), the symmetric states of a uniaxial path
        out.append(("tension_uniaxial_exact", ramp(lat(a), 8), lat(a * 1.05)))
        # unloading from the softening branch (the step goes back towards zero, above the elastic line)
        out.append(("tension_unloading", ramp(lat(a), 8), lat(a * 0.7) + d))
        # reloading: unloaded and committed, the step loads again
        path = ramp(lat(a), 8) + ramp(lat(0.5 * a), 3, lat(a))
        out.append(("tension_reloading", path, lat(0.65 * a) + d))
        # compression: uniaxial compression up to and past the peak (f_c 68.2 at ~-3e-3)
        c = rng.uniform(-4e-3, -1.5e-3)
        out.append(("compression", ramp(lat(c), 10), lat(c * 1.05) + d))
        out.append(("compression_uniaxial_exact", ramp(lat(c), 10), lat(c * 1.05)))
        # the compressive (volumetric + deviatoric) lower boundary of Eq. 24: only under high confinement for these constants
        hc = rng.uniform(-3.2e-2, -2.6e-2); hy = np.array([hc, hc * rng.uniform(0.9, 1.0), hc * rng.uniform(0.9, 1.0), 0, 0, 0])
        out.append(("compression_boundary", ramp(hy, 20), hy * 1.02 + d))
        out.append(("compression_boundary_hydrostatic_exact", ramp(np.array([hc] * 3 + [0] * 3), 20), np.array([hc * 1.02] * 3 + [0] * 3)))
        # shear on the frictional boundary under compression
        s = rng.uniform(1e-3, 4e-3)
        ce = np.array([-5e-4, -5e-4, -5e-4, 0.0, 0.0, 0.0]); se = ce + np.array([0, 0, 0, s, 0.3 * s, 0])
        out.append(("shear_frictional", ramp(ce, 3) + ramp(se, 8, ce), se * 1.05 + d))
        # mixed: tension in x, compression in y, shear, from a random committed path
        m = np.array([rng.uniform(2e-4, 1e-3), rng.uniform(-1.5e-3, -3e-4), rng.uniform(-2e-4, 2e-4), *rng.uniform(-8e-4, 8e-4, 3)])
        out.append(("mixed", ramp(m, 8), m * 1.04 + 1e-5 * rng.normal(size=6)))
    return out


def counts(mat, e, st):
    return tuple(int(v[0]) for v in mt.tangent_m7(np.asarray(e, float)[None], st, mat, np.array([H_BAND]), info=True)[2].values())


def switch_point(mat, path, e):
    """A strain within ~1e-14 of a branch switch on the last step: along e(t) = e_c + t (e - e_c) from the committed strain e_c, the
    largest t in (0, 1) where the branches of the planes (counts) differ from those at t = 1, by bisection. None if none differs."""
    st = drive(mat, path); e_c = np.asarray(path[-1], float); e = np.asarray(e, float)
    c1 = counts(mat, e, st)
    ts = np.r_[1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, np.linspace(0.02, 0.98, 49)]
    lo = next((t for t in ts[::-1] if counts(mat, e_c + t * (e - e_c), st) != c1), None)
    if lo is None:
        return None
    hi = 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if counts(mat, e_c + mid * (e - e_c), st) != c1:
            lo = mid
        else:
            hi = mid
    return e_c + hi * (e - e_c), st


def main():
    t0 = time.time(); rng = np.random.default_rng(29)
    mat = material()
    rows = []
    for name, path, e in states(rng, 12):
        st = drive(mat, path)
        sig_ad, D_ad = mt.tangent_m7(np.asarray(e, float)[None], st, mat, np.array([H_BAND]))
        s_fast = sig_of(mat, e, st, fast=True); s_ref = sig_of(mat, e, st, fast=False)
        hf = 1e-6 * np.abs(e).max()                                            # the FD step relative to the strain (rounding vs truncation)
        D1 = fd(mat, e, st, hf); D2 = fd(mat, e, st, 0.1 * hf)
        Dr = fd(mat, e, st, hf, fast=False)
        switch = rel(D1, D2) > 1e-7
        row = dict(state=name, err_fd_fast=rel(D_ad[0], D1), err_fd_ref=rel(D_ad[0], Dr), fd_h_vs_h10=rel(D1, D2), switch=bool(switch),
                   sig_ad_vs_fast=rel(sig_ad[0], s_fast), sig_ad_vs_ref=rel(sig_ad[0], s_ref),
                   asym=float(np.abs(D_ad[0] - D_ad[0].T).max() / np.abs(D_ad[0]).max()),
                   secant_err=rel(mpl.response_m7(np.asarray(e, float)[None], st, mat, np.array([H_BAND]))[1][0], D1),
                   sig_norm=float(np.abs(s_fast).max()))
        if switch:
            row["err_forward"] = rel(D_ad[0], fd(mat, e, st, 0.1 * hf, side=1))
            row["err_backward"] = rel(D_ad[0], fd(mat, e, st, 0.1 * hf, side=-1))
            row["err_one_sided"] = min(row["err_forward"], row["err_backward"])
        row["branches"] = dict(zip(("tensile", "lower", "frictional", "reload"), counts(mat, e, st)))
        rows.append(row)
    # points at a branch switch (constructed): reloading onto the tensile boundary, the step into compression, into the friction
    lat = lambda a: np.array([a, -0.2 * a, -0.2 * a, 0.0, 0.0, 0.0])            # noqa: E731
    sw = [("switch_reload_to_tensile", ramp(lat(8e-4), 8) + ramp(lat(4e-4), 3, lat(8e-4)), lat(1.0e-3)),
          ("switch_tension_onset", ramp(lat(2e-5), 2), lat(1.2e-4)),
          ("switch_friction", ramp(np.array([-5e-4, -5e-4, -5e-4, 0, 0, 0]), 3), np.array([-5e-4, -5e-4, -5e-4, 4e-3, 1e-3, 0]))]
    for name, path, e_end in sw:
        r = switch_point(mat, path, e_end)
        if r is None:
            rows.append(dict(state=name, found=False, switch=True)); continue
        e, st = r
        _, D_ad = mt.tangent_m7(e[None], st, mat, np.array([H_BAND]))
        hf = 1e-6 * np.abs(e).max()
        D1 = fd(mat, e, st, hf); D2 = fd(mat, e, st, 0.1 * hf)
        # one-sided along the step direction d (into the branches the update takes at e, those of t = 1) and against it
        d = (e_end - np.asarray(path[-1], float)); d = d / np.abs(d).max()
        hd = hf; s0 = sig_of(mat, e, st)                                        # Richardson of the one-sided differences at hd and hd/2
        one = lambda sg: (2 * (sig_of(mat, e + 0.5 * sg * hd * d, st) - s0) / (0.5 * sg * hd) - (sig_of(mat, e + sg * hd * d, st) - s0) / (sg * hd))  # noqa: E731
        jf = one(1.0); jb = one(-1.0)
        jad = D_ad[0] @ d
        rows.append(dict(state=name, found=True, switch=True, err_fd_fast=rel(D_ad[0], D1), fd_h_vs_h10=rel(D1, D2),
                         err_forward=rel(jad, jf), err_backward=rel(jad, jb), err_one_sided=rel(jad, jf),
                         forward_vs_backward=rel(jf, jb), branches=dict(zip(("tensile", "lower", "frictional", "reload"), counts(mat, e, st))),
                         sig_ad_vs_fast=0.0, sig_norm=float(np.abs(sig_of(mat, e, st)).max()), secant_err=np.nan, asym=np.nan))
    summary = {}
    for name in dict.fromkeys(r["state"] for r in rows):
        rs = [r for r in rows if r["state"] == name and r.get("found", True)]; sm = [r for r in rs if not r["switch"]]
        if not rs:
            summary[name] = dict(points=0, found=False); continue
        summary[name] = dict(points=len(rs), switch_points=len(rs) - len(sm),
                             max_err_smooth=max([r["err_fd_fast"] for r in sm], default=None),
                             max_err_smooth_ref=max([r["err_fd_ref"] for r in sm], default=None),
                             max_err_switch_one_sided=max([r["err_one_sided"] for r in rs if r["switch"]], default=None),
                             max_sig_ad_vs_fast=max(r["sig_ad_vs_fast"] for r in rs),
                             mean_branches={b: float(np.mean([r["branches"][b] for r in rs])) for b in ("tensile", "lower", "frictional", "reload")},
                             forward_vs_backward=max([r.get("forward_vs_backward", 0.0) for r in rs]),
                             median_secant_err=float(np.nanmedian([r["secant_err"] for r in rs])),
                             max_asym=float(np.nanmax([r["asym"] for r in rs])),
                             sig_range=[min(r["sig_norm"] for r in rs), max(r["sig_norm"] for r in rs)])
    out = dict(material=dict(E=24000.0, nu=0.2, fc=68.2, band=H_BAND, **FIT), h_fd="1e-6 max|eps| (and a tenth of it for the switch test); one-sided along the step: Richardson of 1e-6 and 5e-7 max|eps|", seconds=time.time() - t0,
               summary=summary, points=rows)
    (HERE / "m7_tangent_check.json").write_text(json.dumps(out, indent=1))
    for k, v in summary.items():
        if not v.get("points"):
            print(k, "no switch found"); continue
        f = lambda x: "-" if x is None else "%.2e" % x                                             # noqa: E731
        print(f"{k:18s} n={v['points']:3d} switch={v['switch_points']:2d} err max {f(v['max_err_smooth'])} (ref {f(v['max_err_smooth_ref'])})"
              f"  one-sided at switch {f(v['max_err_switch_one_sided'])} (fwd vs bwd {f(v['forward_vs_backward'])})  secant median {v['median_secant_err']:.2e}  asym {v['max_asym']:.2e}"
              f"  |sig| {v['sig_range'][0]:.2f}-{v['sig_range'][1]:.2f} MPa  planes {v['mean_branches']}")
    print("seconds %.1f" % out["seconds"])


if __name__ == "__main__":
    main()
