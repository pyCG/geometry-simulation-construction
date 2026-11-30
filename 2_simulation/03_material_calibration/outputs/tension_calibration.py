"""The calibration on the tension coupons alone, the bending coupons are the validation (user, 3 Nov 2026: "you need to calibrate it only on the tension, and then you validate it with
the bending one using the calibration from the tension, this drops in the curve does not exist, after the concrete cracks in tension the system damages and lose stiffness and the stiffness of
the system is given by the reinforcement").

The point law of the tension coupon, F(eps) = A_c sigma_c(eps) + A_f E_r eps, at the band of the wedge of that coupon. E and f_c are held as measured, f_t, G_F and E_r are searched by the
trust region of fesolver.calib.search against the mean of the tests, with the force not allowed to fall after the cracking. For Cementitious2 this is, at the start of the softening,
    A_c |d sigma / d eps| <= A_f E_r   ->   G_F >= 1.354 A_c f_t^2 l_b / (A_f E_r).
f_ru = E_r eps_u / 1.01 with eps_u the mean failure strain of the tension tests. Three sets, as every calibration: M7 alone, Cementitious2 alone, common.

calibrate(recalculate=False): the sets, on the disk in calibration/WB2.0-LC3/tension_only/result.json. python outputs/tension_calibration.py [c2|m7|common|all] runs them."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _paths   # noqa: E402  the solver of stage 05 and the laboratory data (public repository, 29 Nov 2026)
import module_calibration as mc                                # noqa: E402
from fesolver import microplane as mp                           # noqa: E402
from fesolver.calib import project as pj, search as ts          # noqa: E402

FOLDER = _paths.PROJECT                                         # the coupon project with its tests (laboratory data, WB_LAB_DATA)
OUT = HERE / "tension_only"                                     # the sets, beside the scripts (in the PhD: FOLDER / "tension_only")
BAND = 27.4                                                     # the band of the wedges of the tension coupon, (2 A)^(1/2), 30 x 25 mm
START = dict(f_t=4.5, G_F=0.8, E_r=114000.0)
BOUNDS = dict(f_t=(1.5, 8.0), G_F=(0.05, 3.0), E_r=(90000.0, 230000.0))
FREE = ("f_t", "G_F", "E_r")
C1, C2 = 3.0, 6.93


class Tests:
    """The tension tests of the project."""
    def __init__(self):
        self.P = pj.load(FOLDER); C, T = self.P["concrete"], self.P["specimens"]["tension"]
        self.E, self.f_c, self.nu = float(C["E"]), float(C["f_c"]), float(C["nu"])
        self.A_c, self.A_f = T["b"] * T["h"], T["n_r"] * T["A_r"]; self.gauge = float(T["gauge"])
        sc = pj.scan(FOLDER, self.P, full=True)
        self.curves = [c[1:] for c in sc["tension"].get("curves", [])]; self.labels = [c[0] for c in sc["tension"].get("curves", [])]

    def mean(self, E_r):
        a = self.P["averaging"]["tension"]
        g, m, _ = pj.ex.mean_curve(self.curves, self.E * self.A_c + E_r * self.A_f, n=a["n"], blend=a["blend"], win=a["window"])
        return g, m

    def eps_u(self, E_r):
        v = pj.ex.failure_points(self.curves, self.E * self.A_c + E_r * self.A_f)
        return float(np.mean(v)), v


def hordijk(x):
    x = np.clip(x, 0.0, 1.0)
    return (1 + (C1 * x) ** 3) * np.exp(-C2 * x) - x * (1 + C1 ** 3) * np.exp(-C2)


def sigma_c2(t, f_t, G_F, eps, band=BAND):
    """Cementitious2 along its axis: linear to f_t, then the split eps = sigma/E + e_cr with Hordijk over w_c = 5.14 G_F/f_t, the crack strain e_cr as the running parameter."""
    wc = 5.14 * G_F / f_t
    ec = np.r_[0.0, np.geomspace(1e-7, 3.0 * wc / band, 4000)]; s = f_t * hordijk(ec * band / wc); e = s / t.E + ec
    return np.where(np.asarray(eps) <= f_t / t.E, t.E * np.asarray(eps), np.interp(eps, e, s))


def sigma_m7(t, f_t, G_F, eps, band=BAND):
    q = mc.m7_band(t.E, float(f_t), t.f_c, float(G_F), band)
    if q is None:
        return None
    s, _, _ = mp.uniaxial(mp.M7(E=t.E, nu=t.nu, fc=t.f_c, k1=q["k1"], c17=q["c17"], h0=q["h0"]), eps, h=band)
    return s


SIGMA = dict(c2=sigma_c2, m7=sigma_m7)


def force(t, law, f_t, G_F, E_r, eps):
    s = SIGMA[law](t, f_t, G_F, eps)
    return None if s is None else t.A_c * s + t.A_f * E_r * np.asarray(eps)


def fall(F):
    """The largest fall of the force below what it reached before."""
    return float(np.max(np.maximum.accumulate(F) - F))


def residuals(t, laws, x):
    g, Fm = t.mean(x["E_r"]); out = {}; fine = np.r_[np.linspace(0, 2e-3, 201)[1:], g[g > 2e-3]]
    for l in laws:
        F = force(t, l, x["f_t"], x["G_F"], x["E_r"], fine)
        if F is None:
            return None
        Fg = np.interp(g, np.r_[0.0, fine], np.r_[0.0, F])
        out[l + ":T"] = (Fg - Fm) / Fm.max() / np.sqrt(len(g))
        out[l + ":fall"] = np.array([100.0 * fall(F) / Fm.max()])          # a fall of 0.05 % of the largest force counts like a misfit of 5 %
    return out


def search(t, laws, x0, log=print, procs=8):
    def evaluate(pts):
        if "m7" in laws:
            mc.prepare([(t.E, p["f_t"], t.f_c, p["G_F"], BAND, False) for p in pts], procs)
        return [residuals(t, laws, p) for p in pts]
    t0 = time.time(); x = dict(x0)
    for _ in range(6):
        try:
            xf, res, hist, n = ts.search(evaluate, x, FREE, BOUNDS, delta=4.0, max_iter=15, log=log)
            break
        except ValueError as e:
            if "out of reach" not in str(e):
                raise
            x["G_F"] = round(min(1.3 * x["G_F"], BOUNDS["G_F"][1]), 2); log("start out of reach, G_F to %.2f" % x["G_F"])
    else:
        raise RuntimeError("no start within reach")
    f_t, G_F, E_r = ts.key(xf); eu, eus = t.eps_u(E_r)
    misfit = {k: float(np.linalg.norm(v)) for k, v in res.items()}
    return dict(laws=list(laws), f_t=f_t, G_F=G_F, E_r=E_r, f_ru=round(E_r * eu / 1.01, 1), eps_u=eu, eps_u_tests=eus, E=t.E, f_c=t.f_c, band=BAND, misfit=misfit, points=n, seconds=time.time() - t0, history=hist)


def path():
    OUT.mkdir(exist_ok=True)
    return OUT / "result.json"


def calibrate(recalculate=False, which=("c2", "m7", "common"), log=print):
    """The three sets of the tension coupons, read from the disk unless recalculate."""
    f = path(); R = json.loads(f.read_text()) if f.exists() else {}
    t = Tests()
    for k in which:
        if k in R and not recalculate:
            continue
        x0 = dict(START)
        if k == "common" and "c2" in R and "m7" in R:                 # in the middle of the two, as the calibration of the app
            x0 = {q: 0.5 * (R["c2"][q] + R["m7"][q]) for q in FREE}
        R[k] = search(t, ("m7", "c2") if k == "common" else (k,), x0, log=lambda m, k=k: log("%s: %s" % (k, m)))
        R = {**(json.loads(f.read_text()) if f.exists() else {}), k: R[k]}    # another run may have written its set meanwhile
        tmp = f.with_suffix(".%d.tmp" % os.getpid()); tmp.write_text(json.dumps(R, indent=1)); tmp.replace(f)
        log("%s: f_t %.2f, G_F %.2f, E_r %.0f, f_ru %.0f, misfit %s, %d points in %.0f s" % (k, R[k]["f_t"], R[k]["G_F"], R[k]["E_r"], R[k]["f_ru"], {a: round(100 * b, 2) for a, b in R[k]["misfit"].items()}, R[k]["points"], R[k]["seconds"]))
    return R


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "all"
    calibrate(recalculate=True, which=("c2", "m7", "common") if a == "all" else (a,))
    print("ALL DONE", flush=True)
