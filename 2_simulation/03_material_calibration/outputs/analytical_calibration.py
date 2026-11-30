"""The coupons and their N-M interaction from the section, without the FE (user, 1 Nov 2026: "is there a way to calibrate
analytically? and the N-M interaction of textile with the parabol and the triangular relation"; "the textile is in the
middle"; "the parabola N-M is simplified as a triangle, search at literature from Scholzen and Hawkins").

The N-M interaction of a textile-reinforced section has three forms in the literature. All are per coupon here:
triangle(s): the bi-linear envelope of [Scholzen et al. 2015], a triangle through the three strengths in pure tension,
    pure bending and pure compression, utilisation = max(n/n_t, -n/n_c) + |m|/m_R
trilinear(s): the fourth point of [Hawkins et al. 2017, as described in Hawkins et al. 2018], the triangular concrete
    stress distribution, f_c at one face and 0 at the other [the forces derived here]
envelope(s): the analytical envelope of [Hawkins et al. 2018], the strain planes causing failure over 500 layers, the
    parabola-rectangle in compression, no concrete tension, the rovings linear with no strength in compression
strengths(E_r): what these take from the tests

The coupons from the section keep the laws of the FE calibration, the parabola in compression and Hordijk's softening
over the crack spacing, the rovings at mid-depth:
tension(p): the tension coupon, concrete and rovings in parallel [Aveston et al. 1971]
moment_curvature(p): N = 0 over the 100 x 15 mm section, M(kappa)
bending(p): the three-point bending coupon from M(kappa), the deflection by the unit load
fit(coupon): f_t, G_F, E_r with the least largest misfit, in the box of the FE search
calibrate(recalculate): the sets -> outputs/analytical_calibration.json; table(res): them as a table
coupons(res), nm(E_r): the figures of the notebook"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent                   # outputs/
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
import identify_point as ip                               # noqa: E402  hordijk, the tension tests
import material_study as ma                               # noqa: E402  E, f_c, A_c, A_f, s, the tests' means
from calibration_search import BOUNDS                     # noqa: E402  the box of the FE search

B, H_S, L_S = 100.0, 15.0, 500.0                          # the coupons' section and the bending span [mm]
S = ma.H_POINT                                            # the mean crack spacing of the tension tests [mm]
EPS_C2 = 2.0 * ma.F_C / ma.E_C                            # the parabola's peak strain, initial slope E [derived here]
Z = (np.arange(500) + 0.5) / 500 * H_S - H_S / 2         # the mid-points of 500 layers [Hawkins et al. 2018], z from mid-depth to the tension face
DZ = H_S / len(Z)
Z_C = Z[2::5]; DZ_C = 5 * DZ                              # every fifth layer for the coupons' M(kappa), the same curves in a fifth of the time
_TM = {}


def parabola(eps):
    """The parabola-rectangle in compression with n = 2 [EN 1992-1-1 Eq. 3.17], tension positive, 0 in tension."""
    e = np.minimum(np.maximum(-np.asarray(eps, float), 0.0) / EPS_C2, 1.0)
    return -ma.F_C * (2.0 * e - e * e)


def sigma_c(eps, f_t, G_F, h=S):
    """The concrete stress at the strains eps: the parabola, the line to f_t, Hordijk's softening over the band h."""
    eps = np.asarray(eps, float); e_cr = f_t / ma.E_C
    t = f_t * ip.hordijk(np.maximum(eps - e_cr, 0.0) * h / (5.14 * G_F / f_t))
    return np.where(eps >= 0.0, np.where(eps <= e_cr, ma.E_C * eps, t), parabola(eps))


def _tension_mean(E_r):
    k = round(E_r, -3)
    if k not in _TM:
        _TM[k] = ma.tension_mean(k)
    return _TM[k]


def tension(p):
    """The tension coupon at the strains of the tests' mean: F_T = A_c sigma_c + A_f E_r eps; (eps, F_T, mean)."""
    f_t, G_F, E_r = p
    g, Fm = _tension_mean(E_r)
    return g, ma.A_c * sigma_c(g, f_t, G_F) + ma.A_f * E_r * g, Fm


def moment_curvature(p):
    """M(kappa) of the coupon section: for every curvature the strain eps_0 at mid-depth with N = 0 by bisection (the
    rovings at mid-depth carry A_f E_r eps_0 and have no lever arm), then M = b sum sigma_c z dz; (kappa, eps_0, M)."""
    f_t, G_F, E_r = p
    k = np.r_[0.0, np.geomspace(1e-7, 4e-3, 700)]
    lo, hi = np.full(k.shape, -0.02), np.full(k.shape, 0.02)

    def N(e0):
        eps = e0[:, None] + k[:, None] * Z_C[None, :]
        return B * DZ_C * sigma_c(eps, f_t, G_F).sum(1) + ma.A_f * E_r * np.maximum(e0, 0.0)
    for _ in range(50):                                  # N rises with eps_0: bisection
        mid = 0.5 * (lo + hi); up = N(mid) > 0.0
        hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
    e0 = 0.5 * (lo + hi)
    eps = e0[:, None] + k[:, None] * Z_C[None, :]
    return k, e0, B * DZ_C * (sigma_c(eps, f_t, G_F) * Z_C[None, :]).sum(1)


def bending(p, n_x=400):
    """The bending coupon, the curvature at midspan imposed: M(x) = M_m (1 - 2|x|/L), a section cracks once its moment
    has reached the cracking moment and then follows the branch past the crack, its secant to that branch's least
    moment below it, an uncracked section the elastic line [derived here]; w = int kappa(x) m(x) dx with the unit
    load's moment m(x) = (L/2 - |x|)/2, F = 4 M_m/L; (w, F)."""
    k, e0, M = moment_curvature(p)
    i_cr = int(np.argmax(e0 + k * H_S / 2 >= p[0] / ma.E_C))   # the tension face reaches f_t
    M_cr, EI = M[i_cr], M[1] / k[1]
    post_k, post_M = k[i_cr:], M[i_cr:]
    back = np.flatnonzero(post_M[1:] > M_cr)                  # the branch past the crack regains M_cr there
    j_min = int(np.argmin(post_M[:back[0] + 2])) if back.size else int(np.argmin(post_M))
    k_min, M_min = post_k[j_min], post_M[j_min]
    asc_k, asc_M = post_k[j_min:], np.maximum.accumulate(post_M[j_min:])
    x = (np.arange(n_x) + 0.5) / n_x * L_S / 2; dx = L_S / 2 / n_x
    m = (L_S / 2 - x) / 2
    w, F, M_hist = [0.0], [0.0], 0.0
    for km, Mm in zip(k[1:], M[1:]):
        M_hist = max(M_hist, Mm)
        Mx = Mm * (1.0 - 2.0 * x / L_S)
        cracked = M_hist * (1.0 - 2.0 * x / L_S) >= M_cr
        kx = np.where(cracked, np.where(Mx >= M_min, np.interp(Mx, asc_M, asc_k), Mx * k_min / M_min), Mx / EI)
        kx[0] = km if cracked[0] else kx[0]              # the midspan section follows the imposed curvature
        w.append(2.0 * np.sum(kx * m) * dx); F.append(4.0 * Mm / L_S)
    return np.asarray(w), np.asarray(F)


def misfits(p):
    """rho_T and rho_B as in the FE calibration: the rms against the tests' mean over the mean's largest force."""
    _, F, Fm = tension(p)
    w, Fb = bending(p)
    gm, Fbm = ma._bend_mean()
    rT = np.sqrt(np.mean((F - Fm) ** 2)) / Fm.max()
    rB = np.sqrt(np.mean((np.interp(gm, w, Fb) - Fbm) ** 2)) / Fbm.max() if w[-1] >= gm[-1] else 1.0
    return float(rT), float(rB)


def fit(coupon=None, starts=((3.5, 0.6, 113000.0), (4.5, 1.2, 112000.0))):
    """f_t, G_F, E_r with the least largest misfit of both coupons (coupon 0 or 1: of that coupon alone), Nelder-Mead
    from the starts in scaled variables, in the box of the FE search; the set, its misfits, the computation time."""
    t0 = time.time()
    sc = np.array([1.0, 1.0, 1e5])
    box = [BOUNDS[k] for k in ("f_t", "G_F", "E_r")]

    def obj(y):
        q = y * sc
        if not all(a <= v <= b for v, (a, b) in zip(q, box)):
            return 1.0
        m = misfits(tuple(q))
        return max(m) if coupon is None else m[coupon]
    best = min((minimize(obj, np.asarray(s0) / sc, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=500)) for s0 in starts),
               key=lambda r: r.fun)
    q = best.x * sc
    rT, rB = misfits(tuple(q))
    return dict(f_t=float(q[0]), G_F=float(q[1]), E_r=float(q[2]), rho_T=rT, rho_B=rB, dt_s=time.time() - t0)


def calibrate(recalculate=False):
    """The sets from the section, saved -> outputs/analytical_calibration.json: both coupons, and each alone."""
    out = HERE / "analytical_calibration.json"
    if out.exists() and not recalculate:
        return json.load(open(out))
    t0 = time.time()
    fits = [dict(fit(), label="both coupons"), dict(fit(0, [(4.9, 1.2, 112000.0)]), label="tension coupon alone"),
            dict(fit(1, [(2.5, 1.5, 95000.0)]), label="bending coupon alone")]
    json.dump(dict(fits=fits, dt_s=time.time() - t0), open(out, "w"), indent=1)
    return json.load(open(out))


def _p(r):
    return (r["f_t"], r["G_F"], r["E_r"])


def table(res):
    """The sets and their misfits."""
    from module_study import hms, show
    show([{"set": r["label"], "f_t [MPa]": "%.2f" % r["f_t"], "G_F [N/mm]": "%.2f" % r["G_F"], "E_r [GPa]": "%.0f" % (r["E_r"] / 1e3),
           "tension [%]": "%.1f" % (100 * r["rho_T"]), "bending [%]": "%.1f" % (100 * r["rho_B"]), "computed in": hms(r["dt_s"])} for r in res["fits"]],
         "The sets from the section, E %.0f and f_c %.1f held, the box of the FE search; all of them in %s" % (ma.E_C, ma.F_C, hms(res["dt_s"])))


def strengths(E_r):
    """The strengths of the coupon section from the tests, per 100 mm width: n_t the mean largest force of the tension
    tests, m_R the mean largest moment of the bending tests, n_c = f_c b h, the rovings' strength f_ru = n_t/A_f and
    their strain there at E_r; forces in kN, moments in kN m."""
    import material_report as mr
    Nt = [float(np.max(y)) / 1e3 for _, _, y in mr._tension_tests(round(E_r, -3))]
    Mb = [float(np.max(y)) * L_S / 4 / 1e6 for _, y in mr._bending_tests()]
    n_t, m_R = float(np.mean(Nt)), float(np.mean(Mb))
    f_ru = 1e3 * n_t / ma.A_f
    return dict(Nt=Nt, Mb=Mb, n_t=n_t, m_R=m_R, n_c=ma.F_C * B * H_S / 1e3, f_ru=f_ru, eps_fu=f_ru / E_r, E_r=E_r)


def utilisation(n, m, s):
    """[Scholzen et al. 2015; Scholzen 2014 Eq. 5.2]: 1 on the triangle, n tension positive."""
    return np.maximum(n / s["n_t"], -n / s["n_c"]) + np.abs(m) / s["m_R"]


def triangle(s):
    """The triangle of [Scholzen et al. 2015] through (n_t, 0), (0, m_R), (-n_c, 0) and its mirror; (N, M)."""
    return np.array([s["n_t"], 0.0, -s["n_c"], 0.0, s["n_t"]]), np.array([0.0, s["m_R"], 0.0, -s["m_R"], 0.0])


def trilinear(s):
    """The triangle with the fourth point of the triangular concrete stress distribution [Hawkins et al. 2017, as
    described in Hawkins et al. 2018], f_c at one face and 0 at the other: N = -f_c b h/2, M = f_c b h^2/12 [derived
    here]; (N, M)."""
    N3, M3 = -ma.F_C * B * H_S / 2 / 1e3, ma.F_C * B * H_S ** 2 / 12 / 1e6
    return np.array([s["n_t"], 0.0, N3, -s["n_c"], N3, 0.0, s["n_t"]]), np.array([0.0, s["m_R"], M3, 0.0, -M3, -s["m_R"], 0.0])


def envelope(s, eps_cu=None, n=600):
    """The analytical envelope of [Hawkins et al. 2018], half of it, moment positive: the strain planes causing failure,
    the compressed face at -eps_cu or the rovings at mid-depth at eps_fu, up to both faces in tension; no concrete
    tension, the rovings linear with no strength in compression; (N, M) in kN and kN m and the rovings' force in kN."""
    eps_cu = eps_cu or EPS_C2
    top = np.r_[np.full(n, -eps_cu), np.linspace(-eps_cu, s["eps_fu"], n)]
    e0 = np.r_[np.linspace(-eps_cu, s["eps_fu"], n), np.full(n, s["eps_fu"])]   # the strain at mid-depth, that of the rovings
    k = 2.0 * (e0 - top) / H_S
    sc = parabola(e0[:, None] + k[:, None] * Z[None, :])
    T = ma.A_f * s["E_r"] * np.maximum(e0, 0.0) / 1e3
    return B * DZ * sc.sum(1) / 1e3 + T, B * DZ * (sc * Z[None, :]).sum(1) / 1e6, T


def crushing(E_r):
    """The bending coupons failed by crushing: the crushing strain that gives the tests' largest moment at N = 0, for their
    mean and for each; the moment with the parabola's peak strain, without a fitted strain; the rovings' force and strain at
    crushing; F_cr = 4 m_R/L [derived here]."""
    from scipy.optimize import brentq
    s = strengths(E_r)

    def at(e):
        N, M, T = envelope(s, e); i = int(np.argmin(np.abs(N)))
        return float(M[i]), float(T[i])
    root = lambda m: float(brentq(lambda e: at(e)[0] - m, 1e-3, 30e-3, xtol=1e-6))   # noqa: E731
    e = root(s["m_R"]); M_p, T_p = at(EPS_C2); T = at(e)[1]
    return dict(eps_cu=e, eps_cu_tests=[root(m) for m in s["Mb"]], m_R=s["m_R"], m_parabola=M_p, T=T, T_parabola=T_p, n_t=s["n_t"], eps_r=T * 1e3 / (ma.A_f * E_r), F_cr=4e6 * s["m_R"] / L_S, F_parabola=4e6 * M_p / L_S)


def coupons(res):
    """Both coupons computed from the section with the set of both coupons and each coupon's own, against the tests."""
    import matplotlib.pyplot as plt
    import material_report as mr
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), layout="constrained")
    E0 = round(res["fits"][0]["E_r"], -3)
    mr._draw_tests(ax[0], [(1e3 * x, y / 1e3) for _, x, y in mr._tension_tests(E0)])
    g, Fm = ma.tension_mean(E0); ax[0].plot(1e3 * g, Fm / 1e3, c="black", lw=2.4, label="tests, mean")
    gm, Fb = ma._bend_mean()
    mr._draw_tests(ax[1], mr._bending_tests()); ax[1].plot(gm, Fb, c="black", lw=2.4, label="tests, mean")
    for r, c, ls in zip(res["fits"], ("#ef6c00", "#00838f", "#6a1b9a"), ("-", "--", "--")):
        lab = "%s: f_t %.2f, G_F %.2f, E_r %.0f, %.1f %%, %.1f %%" % (r["label"], r["f_t"], r["G_F"], r["E_r"] / 1e3, 100 * r["rho_T"], 100 * r["rho_B"])
        gT, F, _ = tension(_p(r)); ax[0].plot(1e3 * gT, F / 1e3, c=c, ls=ls, lw=1.8, label=lab)
        w, Fw = bending(_p(r)); ax[1].plot(w, Fw, c=c, ls=ls, lw=1.8, label=lab)
    ax[0].set_xlabel(r"strain [$\times10^{-3}$]"); ax[0].set_ylabel("$F$ [kN]"); ax[0].set_xlim(0, 13); ax[0].set_title("tension coupon", fontsize=10)
    ax[1].set_xlabel("$w$ [mm]"); ax[1].set_ylabel("$F$ [N]"); ax[1].set_xlim(0, 62); ax[1].set_ylim(0, 1100); ax[1].set_title("bending coupon", fontsize=10)
    ax[0].set_ylim(bottom=0)
    for a in ax:
        a.legend(fontsize=7.5, loc="upper left")
    plt.show()


def nm(E_r):
    """The three forms of the N-M interaction of the coupon section at the rovings' modulus E_r, whole and near the
    coupons, with the largest force of every tension test and the largest moment of every bending test; then the
    values as a table."""
    import matplotlib.pyplot as plt
    from module_study import show
    s = strengths(E_r); cr = crushing(E_r)
    N, M, T = envelope(s, cr["eps_cu"]); Nb, Mb = triangle(s); Nh, Mh = trilinear(s)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained")
    for a in ax:
        a.plot(np.r_[M, -M[::-1]], np.r_[N, N[::-1]], c="#ef6c00", lw=2.0, label="analytical envelope, parabola-rectangle [Hawkins et al. 2018]")
        a.plot(Mb, Nb, c="#00838f", lw=1.8, label="triangle [Scholzen et al. 2015]")
        a.plot(Mh, Nh, c="#6a1b9a", lw=1.5, ls="--", label="tri-linear, triangular stress point [Hawkins et al. 2017]")
        a.plot(np.zeros(len(s["Nt"])), s["Nt"], "s", c="black", ms=6, label="tension tests, largest force")
        a.plot(s["Mb"], np.zeros(len(s["Mb"])), "D", c="black", ms=6, label="bending tests, largest moment")
        a.axhline(0, c="#9e9e9e", lw=0.8); a.axvline(0, c="#9e9e9e", lw=0.8)
        a.set_xlabel("$M$ [kN m]"); a.set_ylabel("$N$ [kN], tension positive")
    ax[0].set_title("the whole interaction", fontsize=10); ax[0].legend(fontsize=7.5)
    ax[1].set_xlim(-0.02, 0.2); ax[1].set_ylim(-30, 30); ax[1].set_title("near the coupons", fontsize=10)
    plt.show()
    i0, im = int(np.argmin(np.abs(N))), int(np.argmax(M))
    show([{"quantity": a, "value": b} for a, b in (
        ("n_t, the tension tests' mean largest force", "%.1f kN" % s["n_t"]),
        ("m_R, the bending tests' mean largest moment", "%.3f kN m" % s["m_R"]),
        ("n_c = f_c b h", "%.1f kN" % s["n_c"]),
        ("f_ru = n_t/A_f, and its strain at E_r %.0f GPa" % (E_r / 1e3), "%.0f MPa, %.2f %%" % (s["f_ru"], 100 * s["eps_fu"])),
        ("eps_cu from the bending tests' largest moment, mean and per test", "%.2f, %s per mille" % (1e3 * cr["eps_cu"], ", ".join("%.2f" % (1e3 * v) for v in cr["eps_cu_tests"]))),
        ("moment at N = 0 with eps_cu = eps_c2 = %.2f per mille" % (1e3 * EPS_C2), "%.3f kN m" % cr["m_parabola"]),
        ("rovings at crushing", "%.1f kN, %.2f %%, %.0f %% of n_t" % (cr["T"], 100 * cr["eps_r"], 100 * cr["T"] / cr["n_t"])),
        ("force of the crushing, F_cr = 4 m_R/L", "%.0f N" % cr["F_cr"]),
        ("envelope at N = 0", "%.3f kN m, rovings %.1f kN" % (M[i0], T[i0])),
        ("envelope, largest moment", "%.3f kN m at N = %.1f kN" % (M[im], N[im])),
        ("triangular stress point", "%.3f kN m at N = %.1f kN" % (ma.F_C * B * H_S ** 2 / 12 / 1e6, -ma.F_C * B * H_S / 2 / 1e3)))],
        "The N-M interaction of the coupon section, per 100 mm width")
