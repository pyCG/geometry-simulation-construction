"""The N-M interaction of a coupon's section and the coupons computed from the section, without the FE, for a project.

The N-M interaction has three forms in the literature, all per specimen width here:
  triangle   [Scholzen, Chudoba, Hegger 2015; Scholzen 2014 Eqs. 5.1, 5.2]: the three strengths in pure tension, pure
             bending and pure compression joined by straight lines, utilisation = max(n/n_t, -n/n_c) + |m|/m_R
  tri-linear [Hawkins et al. 2017, as described in Hawkins et al. 2018]: the fourth point of the triangular concrete stress
             distribution, f_c at one face and 0 at the other, n = -f_c b h/2, m = f_c b h^2/12 [the forces derived here]
  envelope   [Hawkins et al. 2018]: the strain planes causing failure over 500 layers, the parabola-rectangle of EN 1992-1-1
             Eq. 3.17 with n = 2 in compression, no concrete tension, the rovings linear with no strength in compression; the
             bending coupons failed by crushing, so the crushing strain follows from their largest moments (crushing)
The coupons from the section keep the laws of the FE calibration: the parabola, the line to f_t and Hordijk's softening over
the crack spacing. f_t, G_F and E_r come from a Nelder-Mead search on the largest misfit, in seconds; the search on the FE
starts from them."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize

from . import project as pj

LAYERS = 500


def hordijk(x):
    x = np.asarray(x, float)
    s = (1 + (3 * x) ** 3) * np.exp(-6.93 * x) - x * 28 * np.exp(-6.93)
    return np.where(x < 1, np.maximum(s, 0.0), 0.0)


class Section:
    def __init__(self, folder):
        self.dir = Path(folder); self.P = P = pj.load(self.dir)
        B, T, C = P["specimens"]["bending"], P["specimens"]["tension"], P["concrete"]
        self.b, self.h, self.L = float(B["b"]), float(B["h"]), float(B["span"])
        self.A_f = float(B["n_r"]) * float(B["A_r"])                          # the warp rovings of the section
        self.z_r = float(B["z_r"]) - self.h / 2                               # from mid-depth, the textile's height above the underside
        self.E, self.f_c, self.nu = float(C["E"]), float(C["f_c"]), float(C["nu"])
        self.A_c, self.A_ft, self.s = float(T["b"]) * float(T["h"]), float(T["n_r"]) * float(T["A_r"]), float(T["crack_spacing"])
        self.eps_c2 = 2.0 * self.f_c / self.E                                  # the parabola's peak strain, initial slope E [derived here]
        self.Z = (np.arange(LAYERS) + 0.5) / LAYERS * self.h - self.h / 2     # the layers, z from mid-depth to the tension face
        self.dz = self.h / LAYERS; self.Zc = self.Z[2::5]; self.dzc = 5 * self.dz
        sc = pj.scan(self.dir, P, full=True)
        self.tests = {k: [c[1:] for c in sc[k].get("curves", [])] for k in sc}
        self.labels = {k: [c[0] for c in sc[k].get("curves", [])] for k in sc}
        for k in ("tension", "bending"):
            if not self.tests[k]:
                raise ValueError("no %s test included: put the files into tests/%s/" % (k, k))
        a = P["averaging"]["bending"]
        self.gm, self.Fb, _ = pj.ex.mean_curve(self.tests["bending"], pj.stiffness(P, "bending"), n=a["n"], blend=a["blend"], win=a["window"])
        self._tm = {}

    # ---- the laws ---------------------------------------------------------------------------------------------------
    def parabola(self, eps):
        e = np.minimum(np.maximum(-np.asarray(eps, float), 0.0) / self.eps_c2, 1.0)
        return -self.f_c * (2.0 * e - e * e)

    def sigma_c(self, eps, f_t, G_F):
        eps = np.asarray(eps, float); e_cr = f_t / self.E
        t = f_t * hordijk(np.maximum(eps - e_cr, 0.0) * self.s / (5.14 * G_F / f_t))
        return np.where(eps >= 0.0, np.where(eps <= e_cr, self.E * eps, t), self.parabola(eps))

    def tension_mean(self, E_r):
        k = round(E_r, -3)
        if k not in self._tm:
            a = self.P["averaging"]["tension"]
            self._tm[k] = pj.ex.mean_curve(self.tests["tension"], self.E * self.A_c + k * self.A_ft, n=a["n"], blend=a["blend"], win=a["window"])[:2]
        return self._tm[k]

    # ---- the coupons ------------------------------------------------------------------------------------------------
    def tension(self, p):
        f_t, G_F, E_r = p
        g, Fm = self.tension_mean(E_r)
        return g, self.A_c * self.sigma_c(g, f_t, G_F) + self.A_ft * E_r * g, Fm

    def moment_curvature(self, p):
        """N = 0 by bisection on the strain at mid-depth for every curvature; (kappa, eps_0, M)."""
        f_t, G_F, E_r = p
        k = np.r_[0.0, np.geomspace(1e-7, 4e-3, 700)]
        lo, hi = np.full(k.shape, -0.02), np.full(k.shape, 0.02)

        def N(e0):
            eps = e0[:, None] + k[:, None] * self.Zc[None, :]
            return self.b * self.dzc * self.sigma_c(eps, f_t, G_F).sum(1) + self.A_f * E_r * np.maximum(e0 + k * self.z_r, 0.0)
        for _ in range(50):
            mid = 0.5 * (lo + hi); up = N(mid) > 0.0
            hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
        e0 = 0.5 * (lo + hi)
        eps = e0[:, None] + k[:, None] * self.Zc[None, :]
        return k, e0, self.b * self.dzc * (self.sigma_c(eps, f_t, G_F) * self.Zc[None, :]).sum(1) + self.A_f * E_r * np.maximum(e0 + k * self.z_r, 0.0) * self.z_r

    def bending(self, p, n_x=400):
        """The curvature at midspan imposed; a section cracks once its moment has reached the cracking moment and then
        follows the branch past the crack, an uncracked section the elastic line [derived here]; the deflection by the
        unit load, F = 4 M_m/L; (w, F)."""
        k, e0, M = self.moment_curvature(p)
        i_cr = int(np.argmax(e0 + k * self.h / 2 >= p[0] / self.E))
        M_cr, EI = M[i_cr], M[1] / k[1]
        pk, pM = k[i_cr:], M[i_cr:]
        back = np.flatnonzero(pM[1:] > M_cr)
        j = int(np.argmin(pM[:back[0] + 2])) if back.size else int(np.argmin(pM))
        k_min, M_min = pk[j], pM[j]
        ak, aM = pk[j:], np.maximum.accumulate(pM[j:])
        x = (np.arange(n_x) + 0.5) / n_x * self.L / 2; dx = self.L / 2 / n_x
        m = (self.L / 2 - x) / 2
        w, F, Mh = [0.0], [0.0], 0.0
        for km, Mm in zip(k[1:], M[1:]):
            Mh = max(Mh, Mm)
            Mx = Mm * (1.0 - 2.0 * x / self.L)
            cr = Mh * (1.0 - 2.0 * x / self.L) >= M_cr
            kx = np.where(cr, np.where(Mx >= M_min, np.interp(Mx, aM, ak), Mx * k_min / M_min), Mx / EI)
            kx[0] = km if cr[0] else kx[0]
            w.append(2.0 * np.sum(kx * m) * dx); F.append(4.0 * Mm / self.L)
        return np.asarray(w), np.asarray(F)

    def misfits(self, p):
        _, F, Fm = self.tension(p)
        w, Fb = self.bending(p)
        rT = np.sqrt(np.mean((F - Fm) ** 2)) / Fm.max()
        rB = np.sqrt(np.mean((np.interp(self.gm, w, Fb) - self.Fb) ** 2)) / self.Fb.max() if w[-1] >= self.gm[-1] else 1.0
        return float(rT), float(rB)

    def fit(self, coupon=None, starts=((3.5, 0.6, 113000.0), (4.5, 1.2, 112000.0))):
        """f_t, G_F, E_r with the least largest misfit of both coupons, or of one (coupon 0 or 1), in the box of the search."""
        t0 = time.time(); sc = np.array([1.0, 1.0, 1e5])
        B = self.P["calibration"]["search"]["bounds"]; box = [B[k] for k in ("f_t", "G_F", "E_r")]

        def obj(y):
            q = y * sc
            if not all(a <= v <= b for v, (a, b) in zip(q, box)):
                return 1.0
            m = self.misfits(tuple(q))
            return max(m) if coupon is None else m[coupon]
        best = min((minimize(obj, np.asarray(s0) / sc, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=500)) for s0 in starts), key=lambda r: r.fun)
        q = best.x * sc; rT, rB = self.misfits(tuple(q))
        return dict(f_t=float(q[0]), G_F=float(q[1]), E_r=float(q[2]), rho_T=rT, rho_B=rB, dt_s=time.time() - t0)

    # ---- the N-M interaction ----------------------------------------------------------------------------------------
    def strengths(self, E_r):
        """n_t the tension tests' mean largest force, m_R the bending tests' mean largest moment, n_c = f_c b h, per the
        width of the coupon; f_ru = n_t/A_f; forces in kN, moments in kN m."""
        Nt = [float(np.max(c[1])) / 1e3 for c in self.tests["tension"]]
        Mb = [float(np.max(c[1])) * self.L / 4 / 1e6 for c in self.tests["bending"]]
        n_t, m_R = float(np.mean(Nt)), float(np.mean(Mb))
        f_ru = 1e3 * n_t / self.A_ft
        return dict(Nt=Nt, Mb=Mb, n_t=n_t, m_R=m_R, n_c=self.f_c * self.b * self.h / 1e3, f_ru=f_ru, eps_fu=f_ru / E_r, E_r=E_r)

    def envelope(self, s, eps_cu=None, n=300):
        """Half of the envelope, moment positive: the compressed face at -eps_cu or the rovings at eps_fu, up to both faces
        in tension; (N [kN], M [kN m], the rovings' force [kN])."""
        eps_cu = eps_cu or self.eps_c2
        a = (self.z_r + self.h / 2) / self.h
        top = np.r_[np.full(n, -eps_cu), np.linspace(-eps_cu, s["eps_fu"], n)]
        bot = np.r_[np.linspace(-eps_cu, -eps_cu + (s["eps_fu"] + eps_cu) / a, n), top[n:] + (s["eps_fu"] - top[n:]) / a]
        k = (bot - top) / self.h; e0 = 0.5 * (top + bot)
        sc = self.parabola(e0[:, None] + k[:, None] * self.Z[None, :])
        T = self.A_f * s["E_r"] * np.maximum(top + (bot - top) * a, 0.0)
        return (self.b * self.dz * sc.sum(1) + T) / 1e3, (self.b * self.dz * (sc * self.Z[None, :]).sum(1) + T * self.z_r) / 1e6, T / 1e3

    def crushing(self, E_r):
        """The bending coupons failed by crushing (observed in the tests): eps_cu is the strain of the compressed face that
        gives the tests' largest moment at N = 0, for their mean and for each, and the moment at the parabola's peak strain
        is the prediction without a fitted strain; the rovings' force and strain at crushing show how far rupture is; F_cr =
        4 m/L the force of the three-point test [derived here]."""
        s = self.strengths(E_r)

        def at(e):
            N, M, T = self.envelope(s, e); i = int(np.argmin(np.abs(N)))
            return float(M[i]), float(T[i])

        def root(m):
            try:
                return float(brentq(lambda e: at(e)[0] - m, 1e-3, 30e-3, xtol=1e-6))
            except ValueError:
                return None
        e = root(s["m_R"]); m_p, T_p = at(self.eps_c2); T = at(e)[1] if e else T_p
        return dict(eps_cu=e or self.eps_c2, eps_cu_tests=[root(m) for m in s["Mb"]], eps_c2=self.eps_c2, m_R=s["m_R"], m_parabola=m_p, T=T, T_parabola=T_p, n_t=s["n_t"], eps_r=T * 1e3 / (self.A_f * E_r),
                    utilisation=T / s["n_t"], F_cr=4e6 * s["m_R"] / self.L, F_parabola=4e6 * m_p / self.L)

    def interaction(self, E_r, eps_cu=None):
        """The three forms and the tests, for the page; the envelope at the crushing strain of the tests unless one is given."""
        s = self.strengths(E_r); cr = self.crushing(E_r)
        eps_cu = eps_cu or cr["eps_cu"]
        N, M, T = self.envelope(s, eps_cu)
        n3, m3 = -self.f_c * self.b * self.h / 2 / 1e3, self.f_c * self.b * self.h ** 2 / 12 / 1e6
        i0, im = int(np.argmin(np.abs(N))), int(np.argmax(M))
        eta3 = max(n3 / s["n_t"], -n3 / s["n_c"]) + m3 / s["m_R"]
        return dict(strengths=s, eps_cu=eps_cu, eps_c2=self.eps_c2, crushing=cr,
                    envelope=dict(M=np.r_[M, -M[::-1]].tolist(), N=np.r_[N, N[::-1]].tolist()),
                    triangle=dict(M=[0.0, s["m_R"], 0.0, -s["m_R"], 0.0], N=[s["n_t"], 0.0, -s["n_c"], 0.0, s["n_t"]]),
                    trilinear=dict(M=[0.0, s["m_R"], m3, 0.0, -m3, -s["m_R"], 0.0], N=[s["n_t"], 0.0, n3, -s["n_c"], n3, 0.0, s["n_t"]]),
                    point3=dict(n=n3, m=m3, eta=eta3), at_N0=dict(M=float(M[i0]), T=float(T[i0]), eps_r=float(T[i0] * 1e3 / (self.A_f * E_r))), M_max=dict(M=float(M[im]), N=float(N[im])),
                    labels=self.labels)

    def calibrate(self):
        """The fits and their curves -> results/section.json."""
        t0 = time.time()
        fits = [dict(self.fit(), label="both coupons"), dict(self.fit(0, [(4.9, 1.2, 112000.0)]), label="tension coupon alone"), dict(self.fit(1, [(2.5, 1.5, 95000.0)]), label="bending coupon alone")]
        for r in fits:
            p = (r["f_t"], r["G_F"], r["E_r"])
            g, F, _ = self.tension(p); w, Fw = self.bending(p); k = np.linspace(0, len(w) - 1, 200).astype(int)
            r["tension"] = dict(x=g[::4].tolist(), F=F[::4].tolist()); r["bending"] = dict(x=w[k].tolist(), F=Fw[k].tolist())
        g, Fm = self.tension_mean(fits[0]["E_r"])
        R = dict(fits=fits, dt_s=time.time() - t0, means=dict(tension=dict(x=g[::4].tolist(), F=Fm[::4].tolist()), bending=dict(x=self.gm[::4].tolist(), F=self.Fb[::4].tolist())),
                 tests={k: [dict(zip(("x", "F"), pj.ex.decimate(c[0], c[1], 300))) for c in self.tests[k]] for k in self.tests})
        res = self.dir / "results"; res.mkdir(exist_ok=True)
        (res / "section.json").write_text(json.dumps(R), encoding="utf-8")
        return R
