"""Identification of the two concrete laws on the tension coupon, as a point law (README Eq. 18):
F(eps) = A_c sigma_c(eps) + A_f sigma_r(eps), fitted by least squares to the smoothed mean of the
tests LC3-2 to LC3-5 (reference_curves.json, the mean of the notebook).

The concrete of the coupons is the LC3 of the tests (user, 26 Oct 2026): f_c = 89.5 MPa (50 x 100 mm cylinders)
is kept; E, f_ct and the softening are fitted on the tension mean (user, 26 Oct 2026: "adjust the concrete
parameters so it matches the experimental curve"), the prism values E = 33 500 MPa and f_ctm = 7.14 MPa being the
start. The curve may not drop after the first crack: the Hordijk softening loses concrete stress at the rate
6.957 f_ct / eps_w per unit strain at the crack, the rovings gain E_r A_f, so eps_w = r 6.957 f_ct A_c/(A_f E_r)
with r >= 1. The rovings are those of the FLAT_MODULE_005 deck (user, 28 Oct 2026: "adjust the reinforcement data, so it
matches the WCCM10"), CCReinforcement E_r = 123 880 MPa, f_ru = 1150 MPa, eps_uk 0.00928, with the law of the 3-D
model: sigma_r = E_r eps to f_ru, rupture at 1.01 f_ru/E_r (the deck's 0.009376), then 0.01 f_ru. The fit runs on
the mean up to that rupture strain, beyond it the deck's rovings are broken. Cementitious2: E, f_ct and r (the
softening strain scale eps_w = w_c / s, Hordijk over the mean crack spacing s of the tests) fitted. M7: the same E
and E_r (common to both laws), k1, c17 and h0 fitted with
the compressive peak of the point held at f_c and a penalty on any drop of the curve. The reference keeps the linear part and the first crack: the preload of a test that starts
above zero force (LC3-4, 3.3 kN at zero gauge strain) becomes the strain shift F_0/(E A_c + E_r A_f), the four
tests are averaged on one grid, and the notebook's 21-point moving average is applied only beyond 2 permille
(blended in from 1.5), where it serves the scatter of the roving branch; the raw model is compared with it.
G_f = f_ct w_c / 5.14 with w_c = eps_w s is the fracture energy that the 3-D model uses with its element band.
Writes outputs/point_identification.json (parameters + curves).
Usage: identify_point.py [recalculate] [Er=<MPa>] [fru=<MPa>] [E=<MPa>, E held] [out=<json in outputs/>]
Without flags: the rovings of outputs/rov_cal/calibration_m7.json (calibrate_rovings.py) and E held at 33 500 MPa."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
sys.path.insert(0, str(_paths.LEGACY))
from fesolver import microplane as mp                      # noqa: E402
import fea_steps as fs                                     # noqa: E402

OUT = HERE / "point_identification.json"
REF = json.load(open(_paths.REFERENCE))                     # the tests' curves, laboratory data (WB_LAB_DATA)
C, P = REF["coupon"], REF["identified"]
A_c, A_f = C["b"] * C["h"], C["n_r"] * C["A_r"]
LC3 = dict(E=33500.0, f_ct=7.14, f_c=89.5, f_c_prism=73.2, f_ck=85.1, nu=0.2)   # the coupons' concrete, measured (user, 26 Oct 2026)
ROV = REF["atena_mat"]                                     # the rovings of the FLAT_MODULE_005 deck (user, 28 Oct 2026)
E_R, F_RU = ROV["E_r"], ROV["f_ru"]
EPS_U = 1.01 * F_RU / E_R                                  # rupture strain of the 3-D model's roving law (nonlinear.Reinforcement), the deck's 0.009376


def failure_strain(E_c, E_r):
    """Mean over the tension tests of the gauge strain at the peak force (preloads as strain shifts, as the reference),
    to compare with the rupture strain of the rovings."""
    eu = []
    for c in REF["tension"].values():
        x, y = np.maximum.accumulate(np.asarray(c["eps"], float)), np.asarray(c["F_N"], float)
        if y[0] > 500.0:
            x = x + y[0] / (E_c * A_c + E_r * A_f)
        eu.append(x[y.argmax()])
    return float(np.mean(eu)), [float(v) for v in eu]


EPS_U_MEAN, EPS_U_TESTS = failure_strain(LC3["E"], E_R)


def sigma_r(eps, E_r):
    """The roving law of the 3-D model: linear to f_ru, rupture at EPS_U, the residual 0.01 f_ru beyond."""
    return np.where(eps <= F_RU / E_r, E_r * eps, np.where(eps <= EPS_U, F_RU, 0.01 * F_RU))


WIN = 21


def smooth(m, win=WIN):
    k = np.ones(win) / win
    return np.convolve(np.pad(m, (win // 2, win // 2), mode="edge"), k, mode="valid")


BLEND = (1.5e-3, 2.0e-3)                                   # raw mean below, the notebook's smoothing above


def blend_op(g, m, win=WIN):
    """The reference operator: the raw curve below BLEND[0], its win-point moving average above BLEND[1]."""
    sm = smooth(m, win)
    t = np.clip((g - BLEND[0]) / (BLEND[1] - BLEND[0]), 0.0, 1.0)
    return (1 - t) * m + t * sm


def mean_curve(curves, xk, yk, n=400, E_c=None, E_r=None):
    """The reference: preloads turned into strain shifts, the raw mean of the four tests on one grid, the
    notebook's 21-point smoothing beyond 2 permille only (blend_op)."""
    xs, ys = [], []
    for c in curves:
        x, y = np.maximum.accumulate(np.asarray(c[xk], float)), np.asarray(c[yk], float)
        if y[0] > 500.0:                                    # zeroed under a preload: the strain of that force added
            x = x + y[0] / (E_c * A_c + E_r * A_f)
        xs.append(x); ys.append(y)
    grid = np.linspace(0.0, min(x.max() for x in xs), n)
    m = np.array([np.interp(grid, x, y) for x, y in zip(xs, ys)]).mean(0)
    return grid, blend_op(grid, m), m


def hordijk(x):
    """Hordijk softening sigma/f_ct over x = w/w_c (c1 = 3, c2 = 6.93), zero beyond w_c."""
    x = np.asarray(x, float)
    s = (1 + (3 * x) ** 3) * np.exp(-6.93 * x) - x * 28 * np.exp(-6.93)
    return np.where(x < 1, np.maximum(s, 0.0), 0.0)


def F_c2(eps, E_c, f_ct, eps_w, E_r):
    e_cr = f_ct / E_c
    sig = np.where(eps <= e_cr, E_c * eps, f_ct * hordijk((eps - e_cr) / eps_w))
    return A_c * sig + A_f * sigma_r(eps, E_r)


def sigma_m7(eps, E, k1, c17, h0, h, nu=0.2):
    m7 = mp.M7(E=E, nu=nu, fc=LC3["f_c"], k1=k1, c17=c17, h0=h0)
    s, _, _ = mp.uniaxial(m7, eps, h=h)
    return s


def m7_strengths(E, k1, c17):
    """Uniaxial tensile and compressive peaks of the M7 point (no band scaling)."""
    m7 = mp.M7(E=E, nu=LC3["nu"], fc=LC3["f_c"], k1=k1, c17=c17, h0=None)
    st, _, _ = mp.uniaxial(m7, np.linspace(0, 1.5e-3, 150)[1:])
    sc, _, _ = mp.uniaxial(m7, -np.linspace(0, 1.2e-2, 240)[1:])
    return float(st.max()), float(-sc.min())


def F_m7(eps, E, k1, c17, h0, h, E_r):
    return A_c * sigma_m7(eps, E, k1, c17, h0, h) + A_f * sigma_r(eps, E_r)


def main(recalculate=False, E_r=None, f_ru=None, E_hold=None, out=OUT):
    global E_R, F_RU, EPS_U                                # the rovings of this identification (the deck's by default)
    E_R, F_RU = (E_R if E_r is None else E_r), (F_RU if f_ru is None else f_ru)
    EPS_U = 1.01 * F_RU / E_R
    if out.exists() and not recalculate:
        print("cached:", out); return json.load(open(out))
    s = fs.identify()["s"]                                 # mean crack spacing of the tests [mm]
    # --- Cementitious2: E, f_ct and the softening fitted, the rovings of the deck, no drop after the crack ------
    HSLOPE = 6.957                                         # -d(sigma/f_ct)/d(w/w_c) of Hordijk at w = 0

    def eps_w_of(f_ct_, E_r_, ratio_):
        return ratio_ * HSLOPE * f_ct_ * A_c / (A_f * E_r_)

    t_c2 = time.time()
    E_c, f_ct, E_r, ratio = LC3["E"], 5.0, E_R, 1.5
    for _ in range(3):                                     # the preload shift of the reference uses E and E_r: iterate
        g, Fm, Fraw = mean_curve(list(REF["tension"].values()), "eps", "F_N", E_c=E_c, E_r=E_r)
        fit = g <= EPS_U                                   # the life of the deck's rovings
        def res_c2(p):
            E_, ft_, ra_ = (E_hold, *p) if E_hold else p
            return (F_c2(g[fit], E_, ft_, eps_w_of(ft_, E_r, ra_), E_r) - Fm[fit]) / 1e3
        if E_hold:
            r = least_squares(res_c2, [f_ct, ratio], bounds=([1.0, 1.0], [12.0, 50.0]))
            E_c, (f_ct, ratio) = E_hold, r.x
        else:
            r = least_squares(res_c2, [E_c, f_ct, ratio], bounds=([5e3, 1.0, 1.0], [6e4, 12.0, 50.0]), x_scale=[1e4, 1.0, 1.0])
            E_c, f_ct, ratio = r.x
    eps_w = eps_w_of(f_ct, E_r, ratio)
    Fc2 = F_c2(g, E_c, f_ct, eps_w, E_r)
    w_c = eps_w * s; G_f = f_ct * w_c / 5.14
    c2 = dict(E_c=E_c, f_ct=f_ct, f_c=LC3["f_c"], nu=LC3["nu"], eps_w=eps_w, ratio=ratio, s=s, w_c=w_c, G_f=G_f, E_r=E_r, f_ru=F_RU,
              eps_u=EPS_U, monotone=bool(np.all(np.diff(Fc2[fit]) >= -1e-6)), seconds=time.time() - t_c2,
              rms_kN=float(np.sqrt(np.mean((Fc2 - Fm)[fit] ** 2)) / 1e3), max_dev_kN=float(np.abs(Fc2 - Fm)[fit].max() / 1e3))
    print("Cementitious2: E_c %.0f MPa, f_ct %.2f MPa, eps_w %.4f (w_c %.3f mm over s %.1f mm -> G_f %.3f N/mm), E_r %.0f MPa; rms %.2f kN, max %.2f kN"
          % (E_c, f_ct, eps_w, w_c, s, G_f, E_r, c2["rms_kN"], c2["max_dev_kN"]))
    # --- M7: E and E_r common with Cementitious2; k1, c17, h0 fitted, f_c held, no drop ------------------------
    t0 = time.time()
    E7, E_r7 = E_c, E_r

    def res_m7(q):
        k1_, c17_, h0_ = q
        F = F_m7(g[fit], E7, k1_, c17_, h0_, s, E_r7)
        _, fc_ = m7_strengths(E7, k1_, c17_)
        return np.r_[(F - Fm[fit]) / 1e3, 2.0 * (np.maximum.accumulate(F) - F) / 1e3, 2.0 * (fc_ - LC3["f_c"])]
    r2 = least_squares(res_m7, [1.3e-4, 2.0, 100.0], bounds=([2e-5, 0.1, 5.0], [2e-3, 8.0, 5000.0]), x_scale=[1e-4, 1.0, 100.0],
                       diff_step=[0.02, 0.02, 0.05], ftol=1e-6, xtol=1e-6)
    k1, c17, h0 = r2.x
    ft_m7, fc_m7 = m7_strengths(E7, k1, c17)
    Fm7 = F_m7(g, E7, k1, c17, h0, s, E_r7)
    print("M7 strengths: k1 %.3e, c17 %.3f give f_t %.2f MPa and f_c %.1f MPa (LC3 %.1f)" % (k1, c17, ft_m7, fc_m7, LC3["f_c"]))
    sig_t = sigma_m7(np.linspace(0, 0.012, 600)[1:], E7, k1, c17, h0, s)
    m7 = mp.M7(E=E7, nu=0.2, fc=90.0, k1=k1, c17=c17, h0=h0)
    sig_c, _, _ = mp.uniaxial(m7, -np.linspace(0, 0.012, 300)[1:], h=s)
    e_inel = np.linspace(0, 0.012, 600)[1:]
    G_eq = float(np.trapezoid(sig_t, e_inel) * s)        # the energy of the point's softening over its band, for comparison
    m7p = dict(E=E7, nu=LC3["nu"], f_c=LC3["f_c"], k1=k1, c17=c17, h0=h0, h_point=s, f_t=float(sig_t.max()), f_c_model=float(-sig_c.min()),
               f_t_point=ft_m7, f_c_point=fc_m7, monotone=bool(np.all(np.diff(Fm7[fit]) >= -1.0)), largest_drop_N=float((np.maximum.accumulate(Fm7[fit]) - Fm7[fit]).max()),
               G_eq=G_eq, E_r=E_r7, f_ru=F_RU, eps_u=EPS_U, rms_kN=float(np.sqrt(np.mean((Fm7 - Fm)[fit] ** 2)) / 1e3),
               max_dev_kN=float(np.abs(Fm7 - Fm)[fit].max() / 1e3), seconds=time.time() - t0, nfev=int(r2.nfev))
    print("M7: E %.0f MPa, k1 %.3e, c17 %.3f, h0 %.0f mm (h = s = %.1f), E_r %.0f MPa: f_t %.2f MPa, f_c %.1f MPa, energy of the point %.3f N/mm; rms %.2f kN, max %.2f kN (%d evaluations, %.1f min)"
          % (E7, k1, c17, h0, s, E_r7, m7p["f_t"], m7p["f_c_model"], G_eq, m7p["rms_kN"], m7p["max_dev_kN"], r2.nfev, m7p["seconds"] / 60))
    res = dict(c2=c2, m7=m7p, lc3=LC3, eps_u=EPS_U, eps_u_tests=EPS_U_TESTS, eps_u_tests_mean=EPS_U_MEAN, eps_fit=EPS_U,
               curves=dict(eps=g.tolist(), F_mean=Fm.tolist(), F_mean_raw=Fraw.tolist(), F_c2=Fc2.tolist(), F_m7=Fm7.tolist()),
               note="LC3 concrete of the coupons, f_c 89.5 kept; E, f_ct and the softening fitted to the tension mean up to the rupture "
                    "of the rovings with no drop after the crack; rovings of the FLAT_MODULE_005 deck (user, 28 Oct 2026), E_r 123 880, f_ru 1150, "
                    "rupture at 1.01 f_ru/E_r; point law F = A_c sigma_c(eps) + A_f sigma_r(eps), E and E_r common, "
                    "Cementitious2 G_f over the mean crack spacing s, M7 k1, c17, h0 with its compressive peak at f_c; the mean of LC3-2..5 "
                    "(preloads as strain shifts, raw below 1.5 permille, the notebook's smoothing beyond 2)")
    json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    _a = sys.argv[1:]
    _f = lambda k, d: next((float(a.split("=", 1)[1]) for a in _a if a.startswith(k + "=")), d)   # noqa: E731
    _cf = HERE / "rov_cal" / "calibration_m7.json"          # the record: the rovings found on the three specimens, E of the prisms
    _b = json.load(open(_cf))["best"] if _cf.exists() else {}
    main("recalculate" in _a, E_r=_f("Er", _b.get("E_r")), f_ru=_f("fru", _b.get("f_ru")), E_hold=_f("E", LC3["E"] if _b else None),
         out=next((HERE / a.split("=", 1)[1] for a in _a if a.startswith("out=")), OUT))
