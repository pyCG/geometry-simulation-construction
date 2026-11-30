"""Single-point checks of fesolver/fracture_plastic.py (ATENA CC3DNonLinCementitious2 as the
fracture-plastic model): uniaxial tension against Hordijk over the band, uniaxial compression
against the elliptic hardening and the linear softening, biaxial compression, crack closure.
Stress-free directions are driven to zero stress by a Newton on their strains."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fesolver import fracture_plastic as fpm
from fesolver.cementitious2 import hordijk

MAT = fpm.FracturePlastic(E=23800.0, nu=0.2, ft=2.03, fc=-90.0, Gf=0.134287, wd=-0.5, fc0=-70.3021,
                          eps_cp=-0.0020066, e_ecc=0.52, beta=0.0, fc_red=0.8)
L = 20.0


def drive(mat, path, free, L=L):
    """path: list of (n,6) prescribed strain components (the free ones are solved for zero stress)."""
    st = fpm.new_state_fp(1)
    e = np.zeros(6); out = []
    fr = list(free)
    for target in path:
        e = e.copy(); fixed = [k for k in range(6) if k not in fr]
        e[fixed] = np.asarray(target)[fixed]
        for _ in range(50):
            s, D, new, _ = fpm.response_fp(e[None], st, mat, L=np.array([L]))
            r = s[0, fr]
            if np.abs(r).max() < 1e-7 * max(mat.ft, np.abs(s).max()):
                break
            J = np.empty((len(fr), len(fr))); h = 1e-9
            for a, k in enumerate(fr):
                e2 = e.copy(); e2[k] += h
                J[:, a] = (fpm.response_fp(e2[None], st, mat, L=np.array([L]))[0][0, fr] - s[0, fr]) / h
            e[fr] -= np.linalg.solve(J + 1e-9 * mat.E * np.eye(len(fr)), r)
        s, D, new, _ = fpm.response_fp(e[None], st, mat, L=np.array([L]))
        st = new
        out.append((e.copy(), s[0].copy(), D[0].copy(), st["kap"][0], st["kt"][0].copy()))
    return out


def lin(a, b, n):
    return [np.r_[x, 0, 0, 0, 0, 0] for x in np.linspace(a, b, n)]


if __name__ == "__main__":
    ok = True
    # 1 uniaxial tension: sigma = ft h(w), eps = sigma/E + w/L (Hordijk over the band)
    R = drive(MAT, lin(0, 0.012, 240), free=(1, 2))
    eps = np.array([r[0][0] for r in R]); sig = np.array([r[1][0] for r in R])
    w = np.linspace(0, 0.34, 400); s_ref = MAT.ft * hordijk(w, MAT); e_ref = s_ref / MAT.E + w / L
    post = eps > 2 * MAT.ft / MAT.E
    err = np.abs(sig[post] - np.interp(eps[post], e_ref, s_ref)).max()
    Rp = drive(MAT, lin(0, 1.2 * MAT.ft / MAT.E, 60), free=(1, 2))                 # fine path to the peak
    pk = max(r[1][0] for r in Rp)
    print(f"tension: peak {pk:.4f} (f_t {MAT.ft}), max |sigma - Hordijk| after the peak {err:.2e} MPa"); ok &= abs(pk - MAT.ft) < 2e-3 and err < 2e-3
    # secant matrix reproduces the stress
    e6, s6, D6 = R[150][0], R[150][1], R[150][2]
    print(f"  secant check |D eps - sigma| = {np.abs(D6 @ e6 - s6).max():.2e}"); ok &= np.abs(D6 @ e6 - s6).max() < 1e-6
    # 2 uniaxial compression: onset at fc0, peak fc at eps_cp plastic, linear softening in w = (kap - eps_cp) L to wd
    # (with the tension switched off after yielding (ATENA Sec. 2.2.5) the lateral strain of a stress-driven
    # test is not unique: any extension beyond the elastic and plastic parts is fracturing strain at zero
    # stress, which also lowers f_c through Eq. 2.78; the plastic branch is checked without that switch)
    from dataclasses import replace
    MATC = replace(MAT, crush_kills_tension=False)
    R = drive(MATC, lin(0, -0.012, 400), free=(1, 2))
    eps = np.array([r[0][0] for r in R]); sig = np.array([r[1][0] for r in R]); kap = np.array([r[3] for r in R])
    i_pk = np.argmin(sig)
    print(f"compression: peak {sig[i_pk]:.2f} at eps {eps[i_pk]:.5f} (ref {MAT.fc} at {MAT.fc / MAT.E + MAT.eps_cp:.5f}), kappa there {kap[i_pk]:.5f}")
    ok &= abs(sig[i_pk] - MAT.fc) < 0.5 and abs(kap[i_pk] - MAT.eps_cp) < 2e-4
    onset = eps[np.argmax(kap < -1e-9)]
    print(f"  onset of plastic flow at eps {onset:.5f} (ref fc0/E = {MAT.fc0 / MAT.E:.5f})"); ok &= abs(onset - MAT.fc0 / MAT.E) < 1e-4
    soft = kap < MAT.eps_cp - 1e-4
    s_lin = MAT.fc * (1 - (kap[soft] - MAT.eps_cp) * L / MAT.wd)
    print(f"  softening: max |sigma - fc (1 - w/wd)| = {np.abs(sig[soft] - np.minimum(s_lin, 0)).max():.2e}"); ok &= np.abs(sig[soft] - np.minimum(s_lin, 0)).max() < 0.05
    print(f"  lateral strain at the peak {R[i_pk][0][1]:.5f} (beta = 0: plastic volume preserved)")
    # tension after crushing: zero tensile strength in every direction
    R = drive(MAT, lin(0, -0.004, 40) + [np.r_[-0.004, 0.003, 0, 0, 0, 0]], free=(2,))
    print(f"after crushing (kappa {R[-2][3]:.5f}) a lateral strain of 3e-3 carries {R[-1][1][1]:.3f} MPa (no tension)")
    ok &= R[-2][3] < 0.0 and R[-1][1][1] < 1e-6
    # 3 biaxial compression (sigma_3 free)
    R = drive(MATC, [np.r_[x, x, 0, 0, 0, 0] for x in np.linspace(0, -0.008, 300)], free=(2,))
    sb = np.array([r[1][0] for r in R])
    print(f"biaxial compression: peak {sb.min():.2f} = {sb.min() / MAT.fc:.3f} f_c (Kupfer ~1.16)")
    # 4 crack closure: tension past the peak, then back to compression (unloading to the origin, closed crack elastic)
    path = lin(0, 0.0015, 30) + lin(0.0015, -0.0005, 40)
    R = drive(MAT, path, free=(1, 2))
    e1 = np.array([r[0][0] for r in R]); s1 = np.array([r[1][0] for r in R])
    k = np.argmin(np.abs(e1 - 0.0)); kneg = len(R) - 1
    print(f"closure: stress at eps 0 after cracking {s1[k]:.3f} (secant to the origin -> ~0), at eps -5e-4 {s1[kneg]:.2f} (elastic {MAT.E * -5e-4:.2f})")
    ok &= abs(s1[k]) < 0.05 and abs(s1[kneg] - MAT.E * -5e-4) < 0.5
    print("ALL OK" if ok else "SOME CHECK FAILED")
