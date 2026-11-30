"""Why the bending coupon lies above the tests with the right slopes, from the section: both coupons are points of one map (N, M) = G(eps_0, kappa), the tension coupon on the N axis, the bending coupon on the M axis. The textile may sit at any height, so that its position is checked as well. The derivation is in the markdown of cg_solver_fe.ipynb.

path(p, z_r): the section with N = 0 over the curvature, the shares of the concrete in tension and of the rovings. curve(p, z_r): F(w) of the coupon. cracked(z_r, E_r): the cracked elastic section, its slope 48 E I / L^3.
blocks(): the N-M plane of the concrete between two cracks. position(): the coupon with the textile at z_r = 1, 7.5, 14 mm against the section.
The bending coupon from the tension coupon, nothing fitted on bending: transfer(p): the spacing and the failure point of a set. transfer_variables(): them with the prediction against the tests. failure_plane(): the N-M failure plane. prediction(): F(w)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
try:                                                      # the FE runs of the coupons read the tests at import; the section alone does not
    import coupon_calibration as cc                       # noqa: E402
except FileNotFoundError:                                 # public repository: no laboratory data (WB_LAB_DATA), the closed forms still run
    cc = None
from fesolver import spacing as sp                        # noqa: E402

E_C, F_C = 33500.0, 89.5
B, H, L = 100.0, 15.0, 500.0
A_C, W_C, A_F = B * H, B * H ** 2 / 6.0, 12.95            # the section, its modulus and the warp rovings
L_B, S_T = 26.4, 40.7                                     # the band of the bending mesh, the crack spacing of the tension tests
L_T = 27.4                                                # the band the tension sets are fitted at: their law as a function of the strain, no mesh in the section
G_C = 0.156                                               # the fracture energy of a crack [N/mm], fib Model Code 2010, as in the FE
SETS = (("c2", "Cementitious2 alone", "#ef6c00"), ("common", "common", "#2e7d32"))
Y = (np.arange(300) + 0.5) / 300 * H - H / 2              # layers from mid-depth, y to the tension face
DY = H / len(Y)
EPS_C2 = 2.0 * F_C / E_C
COMMON = dict(f_t=4.45, G_F=0.95, E_r=110000.0, f_ru=1578.6)


def sigma_c(eps, f_t, G_F, beta=1.0, band=L_B):
    """The concrete: the parabola of EN 1992-1-1 Eq. 3.17 in compression, the line to f_t, past it the law of the tension coupons at the spacing ratio beta, fesolver.spacing.envelope, Eq. (21)."""
    eps = np.asarray(eps, float); e_cr = f_t / E_C
    t = f_t * sp.envelope(np.maximum(eps - e_cr, 0.0) * band, 5.14 * G_F / f_t, 5.14 * G_C / f_t, beta)
    e = np.minimum(np.maximum(-eps, 0.0) / EPS_C2, 1.0)
    return np.where(eps >= 0.0, np.where(eps <= e_cr, E_C * eps, t), -F_C * (2.0 * e - e * e))


def path(p=COMMON, z_r=7.5, beta=1.0, band=L_B):
    """The section at N = 0 over the curvature: kappa, eps_0 at mid-depth, M about mid-depth, the forces N_t of the concrete in tension and N_r of the rovings, and their moments about the compression resultant."""
    k = np.r_[0.0, np.geomspace(1e-7, 6e-3, 500)]; e_r = H / 2 - z_r; lo, hi = np.full(k.shape, -0.03), np.full(k.shape, 0.03)

    def N(e0):
        return B * DY * sigma_c(e0[:, None] + k[:, None] * Y[None, :], p["f_t"], p["G_F"], beta, band).sum(1) + A_F * p["E_r"] * np.maximum(e0 + k * e_r, 0.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi); up = N(mid) > 0.0
        hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
    e0 = 0.5 * (lo + hi); s = sigma_c(e0[:, None] + k[:, None] * Y[None, :], p["f_t"], p["G_F"], beta, band); Nr = A_F * p["E_r"] * np.maximum(e0 + k * e_r, 0.0)
    M = B * DY * (s * Y[None, :]).sum(1) + Nr * e_r
    Nt = B * DY * np.maximum(s, 0.0).sum(1); C = B * DY * np.minimum(s, 0.0).sum(1)
    yc = np.divide(B * DY * (np.minimum(s, 0.0) * Y[None, :]).sum(1), C, out=np.full(k.shape, -H / 2), where=C < 0.0)
    Mt = B * DY * (np.maximum(s, 0.0) * (Y[None, :] - yc[:, None])).sum(1); Mr = Nr * (e_r - yc)
    return dict(k=k, e0=e0, M=M, Nt=Nt, Nr=Nr, Mt=Mt, Mr=Mr, eps_r=e0 + k * e_r, eps_f=e0 + k * H / 2, eps_top=e0 - k * H / 2, yc=yc)


def curve(p=COMMON, z_r=7.5, beta=1.0, n_x=400, band=L_B, crush=False):
    """F(w): M(x) = M_m (1 - 2|x|/L), an uncracked section on the elastic line, a cracked one on the ascending branch of M(kappa) [as analytical_calibration.bending], w by the unit load, F = 4 M_m / L; (w, F), the rovings' rupture ends it and, with crush, the compressed face at the peak strain of the parabola."""
    S = path(p, z_r, beta, band); k, M = S["k"], S["M"]
    i_cr = max(int(np.argmax(S["eps_f"] >= p["f_t"] / E_C)), 1); M_cr, EI = M[i_cr], M[1] / k[1]
    pk, pM = k[i_cr:], M[i_cr:]; j = int(np.argmin(pM)) if not (pM[1:] > M_cr).any() else int(np.argmin(pM[:np.flatnonzero(pM[1:] > M_cr)[0] + 2]))
    k_min, M_min = pk[j], pM[j]; ak, aM = pk[j:], np.maximum.accumulate(pM[j:])
    x = (np.arange(n_x) + 0.5) / n_x * L / 2; dx = L / 2 / n_x; m = (L / 2 - x) / 2; w, F, top, eu = [0.0], [0.0], 0.0, 1.01 * p["f_ru"] / p["E_r"]
    for i in range(1, len(k)):
        if S["eps_r"][i] > eu or (crush and -S["eps_top"][i] >= EPS_C2):
            break
        top = max(top, M[i]); Mx = M[i] * (1.0 - 2.0 * x / L); on = top * (1.0 - 2.0 * x / L) >= M_cr
        kx = np.where(on, np.where(Mx >= M_min, np.interp(Mx, aM, ak), Mx * k_min / M_min), Mx / EI); kx[0] = k[i] if on[0] else kx[0]
        w.append(2.0 * np.sum(kx * m) * dx); F.append(4.0 * M[i] / L)
    return np.asarray(w), np.asarray(F)


def cracked(z_r=7.5, E_r=110000.0):
    """The cracked elastic section with no concrete in tension: the neutral axis c from b c^2 E / 2 = A_f E_r (d - c), the lever arm, E I and the slope 48 E I / L^3; zero when the textile lies in the compression zone."""
    d = H - z_r; a = B * E_C / 2.0; b = A_F * E_r; c = (-b + np.sqrt(b * b + 4.0 * a * b * d)) / (2.0 * a)
    EI = b * (d - c) * (d - c / 3.0)
    return dict(d=d, c=c, z=d - c / 3.0, EI=EI, s=48.0 * EI / L ** 3)


def blocks(p=COMMON, a_r=6.8, s_b=15.0, F_at=454.0):
    """Two panels: the concrete stress over the depth at the same force with the two laws, and the concrete between two cracks in the N-M plane, the cracking line, the state at a crack in bending and in tension, the moment M_x that cracks the block alone."""
    f_t = p["f_t"]; N_cr, M_cr = f_t * A_C, f_t * W_C; M_x = f_t / (1.0 / W_C - 1.0 / (a_r * A_C)); fig, (a, ax) = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.5]))
    for beta, c_, name in ((1.0, "#ef6c00", "law of the tension coupons"), (s_b / S_T, "#2e7d32", r"$s_B$ = %g mm, $\beta$ = %.2f" % (s_b, s_b / S_T))):
        P = path(p, 7.5, beta); o = np.flatnonzero(P["k"] > 3e-4); i_ = o[int(np.argmin(np.abs(4.0 * P["M"][o] / L - F_at)))] if beta == 1.0 else i_
        eps = P["e0"][i_] + P["k"][i_] * Y; a.plot(sigma_c(eps, f_t, p["G_F"], beta), H / 2 - Y, c=c_, lw=1.8, label=name)
    a.axhline(7.5, c="#555555", lw=0.8, ls=":"); a.text(0.3, 7.8, "textile", fontsize=8, color="#555555"); a.axvline(f_t, c="#c62828", lw=0.8, ls="--"); a.text(f_t - 0.1, 14.0, "$f_t$", fontsize=9, color="#c62828", ha="right")
    a.set_xlim(-12, 6); a.set_ylim(0, 15); a.set_xlabel(r"$\sigma_c$ [MPa] at midspan, the curvature of the FE force %.0f N" % F_at); a.set_ylabel("height above the tension face [mm]"); a.legend(fontsize=8, loc="lower left", frameon=False); a.grid(lw=0.3)
    n = np.linspace(-16e3, N_cr, 200); ax.plot(n / 1e3, M_cr * (1.0 - n / N_cr) / 1e3, c="#c62828", lw=1.8, label="cracking line, Eq. (15)")
    m = np.linspace(0.0, 70e3, 100); ax.plot(-m / a_r / 1e3, m / 1e3, c="#00838f", lw=1.8, label="bending, concrete at a crack, Eq. (17) at x = 0")
    ax.plot([0, N_cr / 1e3], [0, 0], c="#ef6c00", lw=2.4, label="tension, Eq. (16): the bond rebuilds the whole $f_t A_c$")
    ax.plot(-M_x / a_r / 1e3, M_x / 1e3, "o", c="black", ms=6, zorder=5, label="$M_x$, Eq. (18): the moment alone cracks the block, $F_x$ = %.0f N" % (4 * M_x / L))
    for F_ in (232.0, 275.0):
        ax.axhline(F_ * L / 4 / 1e3, c="#555555", lw=0.8, ls=":")
    ax.text(7.8, 275.0 * L / 4 / 1e3 + 0.8, "first drops of the bending tests", fontsize=8, ha="right", color="#555555")
    ax.set_xlabel("force of the concrete $N_c$ [kN], tension positive"); ax.set_ylabel("moment of the concrete $M_c$ [kN mm]"); ax.set_xlim(-11, 8); ax.set_ylim(-1, 70); ax.grid(lw=0.3); ax.legend(fontsize=8, loc="upper right", frameon=False)
    plt.show()


def _fe(i, kind="bending"):
    return cc._steps(i, kind)


def transfer(p=COMMON):
    """What the N-M section takes from a set of the tension coupons, with the textile at mid-depth: the lever arm a_r and M_x of the block between two cracks, the spacing ratio beta at the moment that cracks the face, and the failure at N = 0: the compressed face at eps_c2, no concrete in tension, against the rupture of the rovings [derived here]."""
    a_r = cracked(7.5, p["E_r"])["z"]; d = H / 2; M_ct = p["f_t"] * W_C; M_x = p["f_t"] / (1.0 / W_C - 1.0 / (a_r * A_C)); beta = H / (6.0 * a_r)
    K = A_F * p["E_r"] * EPS_C2; q = 2.0 / 3.0 * F_C * B; c = (-K + np.sqrt(K * K + 4.0 * q * K * d)) / (2.0 * q)
    T = q * c; eps_r = T / (A_F * p["E_r"]); M_u = T * (d - 3.0 * c / 8.0); eu = 1.01 * p["f_ru"] / p["E_r"]
    return dict(a_r=a_r, M_ct=M_ct, M_x=M_x, F_ct=4.0 * M_ct / L, F_x=4.0 * M_x / L, beta=beta, s_B=beta * S_T, c=c, T=T, eps_r=eps_r, eps_u=eu, M_u=M_u, F_u=4.0 * M_u / L, mode="crushing" if eps_r < eu else "rupture")


def _sets(recalculate=False):
    import tension_calibration as tc
    R = tc.calibrate(recalculate=recalculate, log=lambda m: None)
    return {k: {q: R[k][q] for q in ("f_t", "G_F", "E_r", "f_ru")} for k, _, _ in SETS}


def beta_at(p, z_r=7.5):
    """The spacing ratio of the section at the moment that cracks the face, the rule of the FE, fesolver.spacing.ratio."""
    return float(sp.ratio(p["f_t"] * H * H / 6.0, p["f_t"], H, H / 2 - z_r, sp.lever(H, z_r, A_F, B, E_C, p["E_r"]), S_T))


def blind(p, z_r=7.5):
    """F(w) of the bending coupon from a set of the tension coupons, nothing from the bending tests."""
    return curve(p, z_r, beta_at(p, z_r), band=L_T, crush=True)


def transfer_variables(recalculate=False):
    """From the tension coupon to the bending coupon: every step of a set and the prediction against the tests."""
    from module_study import show
    P = _sets(recalculate); gm, Fm = map(np.asarray, cc.cs._mean_bending()); T = {k: transfer(P[k]) for k, _, _ in SETS}; C = {k: blind(P[k]) for k, _, _ in SETS}; rows = []

    def row(how, sym, var, unit, f, test=""):
        rows.append(dict({"": how, "symbol": sym, "variable": var, "unit": unit}, **{n: f(k) for k, n, _ in SETS}, tests=test))
    row("tension", "f_t", "tensile strength", "MPa", lambda k: "%.2f" % P[k]["f_t"]); row("tension", "G_F", "energy of the law", "N/mm", lambda k: "%.2f" % P[k]["G_F"])
    row("tension", "E_r", "modulus of the rovings", "GPa", lambda k: "%.0f" % (P[k]["E_r"] / 1e3)); row("tension", "s_T", "crack spacing", "mm", lambda k: "%.1f" % S_T)
    row("held", "f_c, E", "concrete", "MPa", lambda k: "%.1f, %.0f" % (F_C, E_C)); row("follows", "ε_c2 = 2 f_c/E", "peak strain of the parabola", "‰", lambda k: "%.2f" % (1e3 * EPS_C2))
    row("follows", "a_r", "lever arm of the cracked section, Eq. (5)", "mm", lambda k: "%.2f" % T[k]["a_r"]); row("follows", "F_ct", "the face reaches f_t, Eq. (8)", "N", lambda k: "%.0f" % T[k]["F_ct"], "first drops 232, 275")
    row("follows", "F_x", "the moment alone cracks the block, Eq. (18)", "N", lambda k: "%.0f" % T[k]["F_x"]); row("follows", "β = h/(6 a_r)", "spacing in bending over spacing in tension, Eq. (19)", "-", lambda k: "%.3f" % T[k]["beta"])
    row("follows", "s_B", "crack spacing in bending, Eq. (20)", "mm", lambda k: "%.1f" % T[k]["s_B"], "not measured")
    for x in (2, 4, 10, 20, 30, 42):
        row("prediction", "F", "at w = %d mm" % x, "N", lambda k, x=x: "%.0f" % np.interp(x, *C[k]) if x <= C[k][0][-1] else "failed", "%.0f" % np.interp(x, gm, Fm))
    row("prediction", "", "first peak of the section", "N", lambda k: "%.0f at w = %.2f mm" % (C[k][1][np.argmax(np.diff(C[k][1]) < 0)], C[k][0][np.argmax(np.diff(C[k][1]) < 0)]), "first drops 232, 275")
    rms = lambda k: np.sqrt(np.mean((np.interp(gm[(gm > 2) & (gm <= C[k][0][-1])], *C[k]) - Fm[(gm > 2) & (gm <= C[k][0][-1])]) ** 2))   # noqa: E731
    row("prediction", "ρ", "rms to the mean of the tests, w > 2 mm", "N", lambda k: "%.0f" % rms(k))
    row("failure", "F_u", "Eq. (22), no concrete in tension", "N", lambda k: "%.0f" % T[k]["F_u"], "751 to 866, mean 817"); row("failure", "", "the curve at failure, with the concrete in tension", "N, mm", lambda k: "%.0f at %.1f" % (C[k][1][-1], C[k][0][-1]), "at 42.8, 48.9, 58.8")
    row("failure", "ε_r / ε_u", "rovings over their failure strain", "%", lambda k: "%.2f / %.2f" % (100 * T[k]["eps_r"], 100 * T[k]["eps_u"])); row("failure", "", "mode", "-", lambda k: T[k]["mode"], "crushing")
    show(rows, "The bending coupon from the tension coupon, nothing fitted on bending")


def failure_plane(recalculate=False):
    """The N-M failure plane from the tension coupon: the analytical envelope of [Hawkins et al. 2018] and the triangle of [Scholzen et al. 2015] through the rupture of the rovings, the predicted moment and the compression of the section, against the largest forces and moments of the tests."""
    import analytical_calibration as ac
    P = _sets(recalculate)["common"]; t = transfer(P); s = ac.strengths(P["E_r"]); n_r = A_F * P["E_r"] * t["eps_u"] / 1e3; n_c = F_C * A_C / 1e3; m_u = t["M_u"] / 1e6
    N, M, _ = ac.envelope(dict(eps_fu=t["eps_u"], E_r=P["E_r"]), EPS_C2)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
    for a in ax:
        a.plot(np.r_[M, -M[::-1]], np.r_[N, N[::-1]], c="#ef6c00", lw=1.8, label="envelope [Hawkins et al. 2018], from the tension coupon and $f_c$")
        a.plot([0, m_u, 0, -m_u, 0], [n_r, 0, -n_c, 0, n_r], c="#00838f", lw=1.6, label="triangle [Scholzen et al. 2015] through $M_u$ of Eq. (22)")
        a.plot(np.zeros(len(s["Nt"])), s["Nt"], "s", c="black", ms=6, label="tension tests, largest force"); a.plot(s["Mb"], np.zeros(len(s["Mb"])), "D", c="black", ms=6, label="bending tests, largest moment")
        a.axhline(0, c="#9e9e9e", lw=0.8); a.axvline(0, c="#9e9e9e", lw=0.8); a.set_xlabel("$M$ [kN m]"); a.set_ylabel("$N$ [kN], tension positive"); a.grid(lw=0.3)
    ax[0].legend(fontsize=8); ax[0].set_title("The whole interaction", fontsize=10); ax[1].set_xlim(-0.02, 0.2); ax[1].set_ylim(-30, 30); ax[1].set_title("Near the coupons", fontsize=10)
    plt.show()


def prediction(recalculate=False):
    """F(w) of the bending coupon from the tension coupon against the tests and the FE with the law of the tension coupons, the cross at the crushing."""
    P = _sets(recalculate); gm, Fm = map(np.asarray, cc.cs._mean_bending()); _, jobs = cc.tension_only()
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
    for ax in (a, b):
        cc._grey(ax, "bending"); ax.plot(gm, Fm, c="black", lw=2.4, label="tests, mean")
        w, F, br, _ = _fe(jobs["common", "c2"]); k = br == 0; ax.plot(np.r_[0, w[k]], np.r_[0, F[k]], c="#9e9e9e", lw=1.3, ls="--", label="FE, the law of the tension coupons as it is")
        for key, name, col in SETS:
            w, F = blind(P[key]); ax.plot(w, F, c=col, lw=1.8, label="prediction, set %s" % name); ax.plot(w[-1], F[-1], "x", c=col, ms=9, mew=2.2)
    a.set_xlim(0, 62); a.set_ylim(bottom=0); a.legend(fontsize=8, loc="upper left"); a.set_title("The whole deflection, the cross: crushing", fontsize=10); b.set_xlim(0, 12); b.set_ylim(0, 520); b.set_title("The first 12 mm", fontsize=10)
    for ax in (a, b):
        ax.set_xlabel("deflection of the loaded line $w$ [mm]"); ax.set_ylabel("force $F$ [N]"); ax.grid(lw=0.3)
    plt.show()


def spacing_jobs(recalculate=False):
    """The FE runs of the three sets of the tension coupons with the spacing of fesolver.spacing, both coupons on the same inputs: (set, law) -> job, started when they are not on the disk."""
    from fesolver import coupon_jobs as cj
    R, _ = cc.tension_only(recalculate)
    return {(s_, l): cj.submit(dict(law=l, element=cc.WEDGE, f_t=R[s_]["f_t"], G_F=R[s_]["G_F"], E_r=R[s_]["E_r"], f_ru=R[s_]["f_ru"], s_T=S_T, G_c=G_C)) for s_, _, l, _ in cc.TENSION_SETS}


def fe_spacing(recalculate=False):
    """The FE with the spacing of every wedge from its moment against the tests, the same inputs on both coupons: the tension coupons, the bending coupons and their first 12 mm."""
    jobs = spacing_jobs(recalculate); _, old = cc.tension_only(); gm, Fm = map(np.asarray, cc.cs._mean_bending()); P = _sets()["common"]
    g_, F_ = cc.cs.ip.mean_curve(list(cc.cs.REF["tension"].values()), "eps", "F_N", E_c=E_C, E_r=P["E_r"])[:2]
    fig, (t, a, b) = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
    cc._grey(t, "tension"); t.plot(1e3 * g_, F_ / 1e3, c="black", lw=2.4, label="tests, mean")
    for ax in (a, b):
        cc._grey(ax, "bending"); ax.plot(gm, Fm, c="black", lw=2.4, label="tests, mean")
        w, F, br, _ = _fe(old["common", "c2"]); k = br == 0; ax.plot(np.r_[0, w[k]], np.r_[0, F[k]], c="#9e9e9e", lw=1.2, ls=":", label="FE, no spacing, Cementitious2")
    for s_, name, l, ls in cc.TENSION_SETS:
        i = jobs[s_, l]
        if not cc._done(i):
            print("%s still running" % name); continue
        w, F, br, _ = _fe(i, "tension"); n = int(np.argmax(F)) + 1; t.plot(np.r_[0, 1e3 * w[:n] / 300.0], np.r_[0, F[:n] / 1e3], c=cc.COLS[l], ls=ls, lw=1.4, label=name)
        w, F, br, _ = _fe(i); k = br == 0
        for ax in (a, b):
            ax.plot(np.r_[0, w[k]], np.r_[0, F[k]], c=cc.COLS[l], ls=ls, lw=1.5, marker="o", ms=2.5, label=name)
        cr = fe_crush(i)
        if cr:
            a.plot(cr[0], cr[1], "x", c=cc.COLS[l], ms=9, mew=2.2)
    w, F = blind(P)
    for ax in (a, b):
        ax.plot(w, F, c="#2e7d32", lw=1.3, ls="-.", label="section, Eq. (21)")
    t.set_xlim(0, 19); t.set_ylim(bottom=0); t.set_xlabel(r"mean strain of the 300 mm gauge  [$\times10^{-3}$]"); t.set_ylabel("force $F$ [kN]"); t.set_title("Tension coupons", fontsize=10); t.legend(fontsize=7, loc="upper left")
    a.set_xlim(0, 62); a.set_ylim(bottom=0); a.set_title("Bending coupons, nothing fitted on them, the cross: the crushing of Eq. (22)", fontsize=10); a.legend(fontsize=7, loc="upper left", ncol=2); b.set_xlim(0, 12); b.set_ylim(0, 520); b.set_title("The first 12 mm", fontsize=10)
    for ax in (a, b):
        ax.set_xlabel("deflection of the loaded line $w$ [mm]"); ax.set_ylabel("force $F$ [N]")
    for ax in (t, a, b):
        ax.grid(lw=0.3)
    plt.show()


def fe_crush(i):
    """The N-M crushing point on an FE run, Eq. (22): the first converged step before the rupture whose compressed face at midspan reaches eps_c2, the elements themselves do not crush on this mesh; (w, F) or None."""
    from fesolver import coupon_jobs as cj, nonlinear as nl, recovery as rc, shell
    from fesolver.coupon_html import CONVERGED
    d = cj.JOBS / i; R = json.load(open(d / "bending.json")); Z = np.load(d / "bending_snapshots.npz"); X, T = Z["nodes"], Z["tets"]; rule = str(Z["rule"]); B, _, _ = nl._gp_B(X, T, rule); P = shell.gp_xyz(X, T, rule)
    a = min(q for q in np.abs(X[T[:, :3], 0]).ravel() if q > 1e-6); el = np.all(np.abs(X[T, 0]) <= a + 1e-6, axis=1); top = P[:, :, 2] > P[:, :, 2].max() - 0.5
    for s_ in range(len(R["w_mm"])):
        if R["relres"][s_] <= CONVERGED and R["broken"][s_] == 0:
            e = np.asarray(rc.gp_strains(B, T, Z["u"][s_].astype(float))).reshape(len(T), -1, 6)[..., 0]
            if -e[el[:, None] & top].mean() >= EPS_C2:
                return R["w_mm"][s_], R["F_N"][s_]
    return None


Z_R = (1.0, 7.5, 14.0)
Z_COL = {1.0: "#b71c1c", 7.5: "#1565c0", 14.0: "#2e7d32"}


def position():
    """The bending coupon with the textile at the heights Z_R above the tension face, FE on the wedge with the spacing of every wedge and, dotted, the section, the common set of the tension coupons."""
    from fesolver import coupon_jobs as cj
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.0), layout="constrained")
    for ax in (a, b):
        cc._grey(ax, "bending")
    for z in Z_R:
        w_, F_ = blind(COMMON, z)
        for ax in (a, b):
            ax.plot(w_, F_, c=Z_COL[z], lw=1.1, ls=":")
        for l, ls in (("c2", "-"), ("m7", "--")):
            i = cj.submit(dict(law=l, element=cc.WEDGE, z_r=z, s_T=S_T, G_c=G_C, **COMMON))
            if not cc._done(i):
                print("z_r = %g mm, %s still running" % (z, l)); continue
            w, F, br, R = _fe(i); k = br == 0
            for ax in (a, b):
                ax.plot(np.r_[0, w[k]], np.r_[0, F[k]], c=Z_COL[z], ls=ls, lw=1.6, marker="o", ms=2.5, label="$z_r$ = %g mm, %s" % (z, cc.NAME[l]))
    a.set_xlim(0, 62); a.set_ylim(0, 3000); a.legend(fontsize=8, loc="upper right", ncol=3); a.set_title("The whole deflection, dotted: the section, grey: the tests", fontsize=10)
    b.set_xlim(0, 12); b.set_ylim(0, 1200); b.set_title("The first 12 mm", fontsize=10)
    for ax in (a, b):
        ax.set_xlabel("deflection of the loaded line $w$ [mm]"); ax.set_ylabel("force $F$ [N]"); ax.grid(lw=0.3)
    plt.show()
