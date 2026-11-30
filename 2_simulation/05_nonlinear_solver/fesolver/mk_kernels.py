"""mk_kernels - compiled kernels of the moment-curvature equilibrium (numba, native on the Apple M1), used by Section._equilibrium.

The same material laws as moment_curvature.sigma_c and sigma_r, written per fibre with their slopes, so that the axial force N(eps_0) and
dN/deps_0 come from one loop over the fibres without temporary arrays:

    n_scan   N at every strain of the bracketing grid, one call for the whole grid (replaces 25 Python calls)
    root     the root of N inside one rising cell of the grid, Newton on the analytic slope, safeguarded by bisection inside the cell,
             to |d eps_0| <= 1e-10 as brentq(xtol=1e-10) of the reference path

params, one float array: E_c, f_c, f_t, G_F, s, eps_cu, eps_c2, E_r, f_ru, eps_ud (0 = rovings, > 0 = reinforcing steel), tension (1/0).
"""
import math

import numpy as np
from numba import njit

C1, C2 = 3.0, 6.93                     # Hordijk


def params_of(m, tension):
    eps_c2 = m.get("eps_c2", 2.0 * m["f_c"] / m["E_c"])
    return np.array([m["E_c"], m["f_c"], m["f_t"], m["G_F"], m["s"], m["eps_cu"], eps_c2, m["E_r"], m["f_ru"], m.get("eps_ud", 0.0), 1.0 if tension else 0.0])


@njit(cache=True, fastmath=False)
def _concrete(eps, p):
    """Stress and slope of the concrete law of sigma_c."""
    E_c, f_c, f_t, G_F, s, eps_cu, eps_c2, tension = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[10]
    if eps < 0.0:
        if -eps > eps_cu:
            return 0.0, 0.0
        e = -eps / eps_c2
        if e >= 1.0:
            return -f_c, 0.0
        return -f_c * (2.0 * e - e * e), f_c * (2.0 - 2.0 * e) / eps_c2
    if tension == 0.0:
        return 0.0, 0.0
    e_cr = f_t / E_c
    if eps <= e_cr:
        return E_c * eps, E_c
    a = s / (5.14 * G_F / f_t)
    x = (eps - e_cr) * a
    if x >= 1.0:
        return 0.0, 0.0
    ex = math.exp(-C2 * x)
    k = (1.0 + C1**3) * math.exp(-C2)
    sig = f_t * ((1.0 + (C1 * x)**3) * ex - x * k)
    dsig = f_t * (3.0 * C1**3 * x * x * ex - C2 * (1.0 + (C1 * x)**3) * ex - k) * a
    return sig, dsig


@njit(cache=True, fastmath=False)
def _roving(eps, p):
    """Stress and slope of sigma_r: rovings (eps_ud = 0) or reinforcing steel."""
    E_r, f_ru, eps_ud = p[7], p[8], p[9]
    if eps_ud > 0.0:
        if abs(eps) > eps_ud:
            return 0.0, 0.0
        sv = E_r * eps
        if sv > f_ru:
            return f_ru, 0.0
        if sv < -f_ru:
            return -f_ru, 0.0
        return sv, E_r
    if eps <= 0.0:
        return 0.0, 0.0
    sv = E_r * eps
    if sv <= f_ru:
        return sv, E_r
    return 0.0, 0.0


@njit(cache=True, fastmath=False)
def n_dn(e0, k, z, b, dz, z0, z_r, a_r, c_r, p):
    """N(eps_0) and dN/deps_0 at the curvature k."""
    n, dn = 0.0, 0.0
    for i in range(z.shape[0]):
        sig, dsig = _concrete(e0 + k * (z0 - z[i]), p)
        n += sig * b[i] * dz
        dn += dsig * b[i] * dz
    for j in range(z_r.shape[0]):
        c2 = c_r[j] * c_r[j]
        sig, dsig = _roving((e0 + k * (z0 - z_r[j])) * c2, p)
        n += a_r[j] * c_r[j] * sig
        dn += a_r[j] * c_r[j] * dsig * c2
    return n, dn


@njit(cache=True, fastmath=False)
def n_scan(grid, k, z, b, dz, z0, z_r, a_r, c_r, p):
    out = np.empty(grid.shape[0])
    for g in range(grid.shape[0]):
        out[g] = n_dn(grid[g], k, z, b, dz, z0, z_r, a_r, c_r, p)[0]
    return out


@njit(cache=True, fastmath=False)
def root(lo, hi, n_lo, n_hi, k, z, b, dz, z0, z_r, a_r, c_r, p, xtol):
    """Root of N in [lo, hi] with N(lo) < 0 <= N(hi): Newton from the secant point, bisection when a step leaves the cell or the slope is not positive."""
    if n_hi == 0.0:
        return hi
    x = lo - n_lo * (hi - lo) / (n_hi - n_lo)
    for _ in range(200):
        f, df = n_dn(x, k, z, b, dz, z0, z_r, a_r, c_r, p)
        if f < 0.0:
            lo = x
        else:
            hi = x
        if f == 0.0:
            return x
        xn = x - f / df if df > 0.0 else 0.5 * (lo + hi)
        if not (lo < xn < hi):
            xn = 0.5 * (lo + hi)
        if abs(xn - x) <= xtol or hi - lo <= xtol:
            return xn
        x = xn
    return 0.5 * (lo + hi)


@njit(cache=True, fastmath=False)
def state(e0, k, z, b, dz, z0, z_r, a_r, c_r, p):
    """N, the moment about z_0, the least concrete strain and the largest roving strain at (eps_0, k): what moment_curvature needs of forces()."""
    n, mom, ec_min, er_max = 0.0, 0.0, 1e300, -1e300
    for i in range(z.shape[0]):
        e = e0 + k * (z0 - z[i])
        sig = _concrete(e, p)[0]
        n += sig * b[i] * dz
        mom += sig * b[i] * (z0 - z[i]) * dz
        if e < ec_min:
            ec_min = e
    for j in range(z_r.shape[0]):
        e = (e0 + k * (z0 - z_r[j])) * c_r[j] * c_r[j]
        f = a_r[j] * c_r[j] * _roving(e, p)[0]
        n += f
        mom += f * (z0 - z_r[j])
        if e > er_max:
            er_max = e
    return n, mom, ec_min, er_max


@njit(cache=True, fastmath=False)
def equilibrium(k, e_prev, z, b, dz, z0, z_r, a_r, c_r, p):
    """Section._equilibrium compiled: the rising cell of N nearest e_prev on the widening grids, its root; nan when none.
    Warm start: 5 strains over the first window first; when N rises through them (one crossing, every step up) the root of that cell is the
    root the 25-point grid finds, otherwise the 25-point grids of the reference decide."""
    g5 = np.linspace(e_prev - 2e-4, e_prev + 2e-4, 5)
    n5 = n_scan(g5, k, z, b, dz, z0, z_r, a_r, c_r, p)
    up = True
    for i in range(4):
        if n5[i + 1] <= n5[i]:
            up = False
    if up and n5[0] < 0.0 and n5[4] >= 0.0:
        for i in range(4):
            if n5[i] < 0.0 and n5[i + 1] >= 0.0:
                return root(g5[i], g5[i + 1], n5[i], n5[i + 1], k, z, b, dz, z0, z_r, a_r, c_r, p, 1e-10)
    for w in (2e-4, 1e-3, 4e-3, 1.5e-2):
        grid = np.linspace(e_prev - w, e_prev + w, 25)
        n = n_scan(grid, k, z, b, dz, z0, z_r, a_r, c_r, p)
        best, dist = -1, 1e300
        for i in range(24):
            if n[i] < 0.0 and n[i + 1] >= 0.0:
                d = abs(grid[i] - e_prev)
                if d < dist:
                    best, dist = i, d
        if best >= 0:
            return root(grid[best], grid[best + 1], n[best], n[best + 1], k, z, b, dz, z0, z_r, a_r, c_r, p, 1e-10)
    return np.nan


@njit(cache=True, fastmath=False)
def curve(kappas, z, b, dz, z0, z_r, a_r, c_r, p):
    """Section.moment_curvature compiled. Returns kappa, M, eps_0 (with the origin), the number of states and the first failure:
    kind 0 none, 1 rovings, 2 concrete, with its kappa and M."""
    n_k = kappas.shape[0]
    ks, ms, es = np.zeros(n_k + 1), np.zeros(n_k + 1), np.zeros(n_k + 1)
    n, e_prev, kind, k_f, m_f, m_max = 1, 0.0, 0, 0.0, 0.0, 0.0
    eps_cu, E_r, f_ru = p[5], p[7], p[8]
    for k in kappas:
        e0 = equilibrium(k, e_prev, z, b, dz, z0, z_r, a_r, c_r, p)
        if np.isnan(e0):
            break
        e_prev = e0
        _, mom, ec_min, er_max = state(e0, k, z, b, dz, z0, z_r, a_r, c_r, p)
        if mom < 0.0:
            break
        if kind == 0 and z_r.shape[0] > 0 and er_max * E_r > f_ru:
            kind, k_f, m_f = 1, ks[n - 1], ms[n - 1]
        elif kind == 0 and -ec_min > eps_cu:
            kind, k_f, m_f = 2, ks[n - 1], ms[n - 1]
        ks[n], ms[n], es[n] = k, mom, e0
        n += 1
        if mom > m_max:
            m_max = mom
        if n > 21 and mom < 0.5 * m_max:
            break
    return ks, ms, es, n, kind, k_f, m_f
