"""
ack - the tension law of a textile reinforced coupon in closed form, ACK theory [Aveston, Cooper and Kelly 1971] with a constant bond flow

A coupon of matrix area A_m and roving area A_f (moduli E_c, E_r) under the axial force N:

    stage I    uncracked, both strain together:            eps = N / (E_c A_m + E_r A_f)                                     (1)
    stage II   multiple cracking at the constant force       N_cr = f_t (A_m + A_f E_r / E_c)                                  (2)
    stage III  cracks at the spacing s, the rovings slip at the constant bond flow T = tau p [N/mm] over each half spacing:
               eps = N / (E_r A_f) - T s / (4 E_r A_f)                                                                          (3)
    rupture    at the crack the rovings carry N:          N_R = f_ru A_f                                                        (4)

A crack forms where the matrix has taken f_t A_m back from the rovings, after the transfer length x' = f_t A_m / T; the spacing of the
final pattern lies between x' and 2 x' and its mean is s = 1.364 x' [Aveston, Cooper and Kelly 1971, random cracking], so

    T = 1.364 f_t A_m / s                                                                                                       (5)

and the offset of stage III, the tension stiffening, is d_eps = T s / (4 E_r A_f) = 0.341 f_t A_m / (E_r A_f), without s.

Identification from the tension tests, each parameter from one feature of the record:
    f_t    from the force of the first crack N_1 (the first drop of more than DROP N), (2)
    E_r    from the slope k of stage III, a straight line through the record between STAGE3 N_cr and 0.95 N_max: E_r = k / A_f
    f_ru   from the largest force, (4)
    T      from the measured mean crack spacing s, (5).
The intercept of the stage III line of the tests, eps_III, is NOT used: it is the check of (3), predicted -d_eps.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "outputs" / "reference_curves.json"
#: the tension coupons LC3-2..5 (coupon_jobs.GEO): 100 x 15 mm, 7 warp rovings of 1.85 mm2, gauge length 300 mm; E_c of the LC3 prisms,
#: s the mean crack spacing counted on the tension tests (moment_curvature.LC3)
COUPON = dict(b=100.0, h=15.0, n_r=7, A_r=1.85, gauge=300.0, E_c=33500.0, s=40.714)
DROP = 300.0                # N: a drop of the force larger than this is a crack
STAGE3 = 1.5                # stage III starts at 1.5 N_cr of the mean (above the cracking plateau of every test)


def tests():
    """{name: (eps, N [N])} of the tension coupons, the strain made monotonic (the extensometer jitters at the start)."""
    R = json.loads(REF.read_text())["tension"]
    return {k: (np.maximum.accumulate(np.asarray(c["eps"], float)), np.asarray(c["F_N"], float)) for k, c in R.items()}


def features(T=None, g=COUPON):
    """Per test: N_1 (first crack), k and eps_III (stage III line N = k (eps - eps_III)), N_max and eps at N_max."""
    T = T or tests()
    first = {}
    for k, (e, N) in T.items():
        M = np.maximum.accumulate(N)
        d = np.flatnonzero(M - N > DROP)
        first[k] = float(M[d[0]]) if len(d) else float("nan")
    N1 = float(np.nanmean(list(first.values())))
    out = {}
    for k, (e, N) in T.items():
        i = int(np.argmax(N))
        sel = (N >= STAGE3 * N1) & (N <= 0.95 * N[i]) & (np.arange(len(N)) < i)
        kk, c0 = np.polyfit(e[sel], N[sel], 1)
        out[k] = dict(N_1=first[k], k=float(kk), eps_III=float(-c0 / kk), N_max=float(N[i]), eps_max=float(e[i]), window=(float(N[sel].min()), float(N[sel].max())))
    return out


def identify(F=None, g=COUPON):
    """The ACK parameters from the mean of the features, and those of each test (key 'per_test')."""
    F = F or features(g=g)
    A_f = g["n_r"] * g["A_r"]
    A_m = g["b"] * g["h"] - A_f

    def one(N_1, k, N_max):
        E_r = k / A_f
        f_t = N_1 / (A_m + A_f * E_r / g["E_c"])
        T = 1.364 * f_t * A_m / g["s"]
        return dict(E_r=E_r, f_t=f_t, f_ru=N_max / A_f, T=T, x_t=f_t * A_m / T, d_eps=T * g["s"] / (4.0 * E_r * A_f), N_cr=N_1)
    mean = {q: float(np.mean([f[q] for f in F.values()])) for q in ("N_1", "k", "N_max", "eps_III")}
    p = one(mean["N_1"], mean["k"], mean["N_max"])
    p.update(A_f=A_f, A_m=A_m, E_c=g["E_c"], s=g["s"], eps_III=mean["eps_III"],
             per_test={n: dict(one(f["N_1"], f["k"], f["N_max"]), eps_III=f["eps_III"]) for n, f in F.items()})
    return p


def curve(p, eps):
    """N(eps) of the tri-linear ACK law (1)-(4): stage I to N_cr, the plateau to stage III, stage III to f_ru A_f, then 0."""
    eps = np.asarray(eps, float)
    EA1 = p["E_c"] * p["A_m"] + p["E_r"] * p["A_f"]
    e1 = p["N_cr"] / EA1                                        # end of stage I
    e2 = p["N_cr"] / (p["E_r"] * p["A_f"]) - p["d_eps"]          # end of the plateau: stage III at N_cr
    e2 = max(e2, e1)
    N3 = p["E_r"] * p["A_f"] * (eps + p["d_eps"])
    N = np.where(eps <= e1, EA1 * eps, np.where(eps <= e2, p["N_cr"], N3))
    eR = p["f_ru"] / p["E_r"] - p["d_eps"]
    return np.where(eps <= eR, N, 0.0)


def strains(p):
    """The corners of the law: end of stage I, end of the plateau, rupture."""
    e1 = p["N_cr"] / (p["E_c"] * p["A_m"] + p["E_r"] * p["A_f"])
    return e1, max(p["N_cr"] / (p["E_r"] * p["A_f"]) - p["d_eps"], e1), p["f_ru"] / p["E_r"] - p["d_eps"]
