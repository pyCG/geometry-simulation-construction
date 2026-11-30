"""Concrete and rovings calibrated on the FLAT_MODULE_005 module against ATENA's curve (the user's request of
2026-10-26): the concrete to the linear part (the first three steps of 0.6 mm, up to the knee), the
rovings' E_r to the second branch (the slope from 2.3 to 9.4 mm, before ATENA's peak).

Kept from measurements: E (identified on the tension mean), f_c 89.5 MPa (LC3 cylinders), G_F 0.164 N/mm
(the concrete's own, 73 f_cm^0.18 N/m, fib MC2010), f_ru 1834 MPa.  Calibrated: f_t, then E_r.

    python outputs/module_calibration.py            # writes outputs/module_calibration.json from the scans in outputs/cal/

m7_constants(E, f_t, f_c, G_F) gives the M7 constants of the same concrete: k1 and c17 so that the
uniaxial peaks of the point are f_t and f_c, h0 so that the energy of the softening over a band h is G_F."""
import os, sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, brentq
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fesolver import microplane as mp

CACHE = HERE / "module_calibration_m7.json"
H_REF = 20.0                                     # band of the energy check [mm], about the module's elements


def _strengths(E, k1, c17, f_c, nu=0.2):
    m7 = mp.M7(E=E, nu=nu, fc=f_c, k1=k1, c17=c17, h0=None)
    st, _, _ = mp.uniaxial(m7, np.linspace(0, 1.5e-3, 150)[1:])
    sc, _, _ = mp.uniaxial(m7, -np.linspace(0, 1.2e-2, 240)[1:])
    return float(st.max()), float(-sc.min())


def _energy(E, k1, c17, f_c, h0, h=H_REF, nu=0.2):
    m7 = mp.M7(E=E, nu=nu, fc=f_c, k1=k1, c17=c17, h0=h0)
    e = np.linspace(0, 0.02, 800)[1:]
    s, _, _ = mp.uniaxial(m7, e, h=h)
    return float(np.trapezoid(np.r_[0.0, s], np.r_[0.0, e]) * h)


def m7_constants(E, f_t, f_c, G_F):
    key = "%.1f_%.4f_%.2f_%.5f" % (E, f_t, f_c, G_F)
    cache = json.load(open(CACHE)) if CACHE.exists() else {}
    if key in cache:
        return tuple(cache[key])
    res = lambda q: [(_strengths(E, q[0], q[1], f_c)[0] - f_t) / f_t, (_strengths(E, q[0], q[1], f_c)[1] - f_c) / f_c]   # noqa: E731
    r = None
    for x0 in ([6.5e-4, 0.2], [1.5e-4, 1.0]):            # two branches of (k1, c17); the first is that of the module's concrete
        r_ = least_squares(res, x0, bounds=([2e-5, 0.05], [2e-3, 10.0]), x_scale=[1e-4, 1.0], diff_step=[0.02, 0.02], xtol=1e-6, ftol=1e-6)
        r = r_ if r is None or r_.cost < r.cost else r
        if r.cost < 1e-8:
            break
    k1, c17 = r.x
    h0 = float(np.exp(brentq(lambda lh: _energy(E, k1, c17, f_c, np.exp(lh)) - G_F, np.log(1.0), np.log(5000.0), xtol=1e-3)))
    cache[key] = [float(k1), float(c17), h0]
    json.dump(cache, open(CACHE, "w"), indent=1)
    return float(k1), float(c17), h0


EQ_CACHE = HERE / "material_equivalence.json"


def _uni(E, k1, c17, f_c, h0, h, e, nu=0.2):
    s, _, _ = mp.uniaxial(mp.M7(E=E, nu=nu, fc=f_c, k1=k1, c17=c17, h0=h0), e, h=h)
    return s


def _peaks_band(E, k1, c17, f_c, h0, h):
    """Uniaxial tensile and compressive peak of the M7 point at the band h (the crack band scaling on)."""
    st = _uni(E, k1, c17, f_c, h0, h, np.linspace(0, 5e-4, 101)[1:])          # the tensile peak lies near f_t/E, about 1e-4
    sc = _uni(E, k1, c17, f_c, h0, h, -np.linspace(0, 2.0e-2, 101)[1:])
    return float(st.max()), float(-sc.min())


def _energy_band(E, k1, c17, f_c, h0, h, f_t, G_F):
    """The energy the uniaxial tensile softening of the point at the band h dissipates per unit area [N/mm]."""
    e = np.linspace(0, max(0.01, 8.0 * G_F / (f_t * h)), 301)[1:]
    return float(np.trapezoid(np.r_[0.0, _uni(E, k1, c17, f_c, h0, h, e)], np.r_[0.0, e]) * h)


def _save_eq(key, val):
    """Merge one entry into the cache of the equivalent constants (read, update, atomic replace: parallel runs lose
    an entry at worst, never the file)."""
    import os, fcntl
    with open(EQ_CACHE.with_suffix(".lock"), "w") as lk:     # one writer at a time: parallel runs keep every entry
        fcntl.flock(lk, fcntl.LOCK_EX)
        c = json.load(open(EQ_CACHE)) if EQ_CACHE.exists() else {}
        c[key] = val
        tmp = EQ_CACHE.with_suffix(".%d.tmp" % os.getpid()); json.dump(c, open(tmp, "w"), indent=1); os.replace(tmp, EQ_CACHE)


TOL = 1e-3                                       # a fit holds when its peaks and its energy are within 0.1 per cent


def valid(v, f_t, f_c, G_F):
    """True when the fit v reaches f_t, f_c and G_F to TOL (the check of every fit, 31 Oct 2026: warm starts from a
    wrong branch had saved fits peaking at 6.9 instead of 7.14 MPa)."""
    return v is not None and abs(v["f_t"] - f_t) <= TOL * f_t and abs(v["f_c"] - f_c) <= TOL * f_c and abs(v["G_F"] - G_F) <= TOL * G_F


def _starts(c, E, f_t, f_c, G_F, h):
    """The starts of a fit: the three cached fits of the same concrete nearest in band, f_t and G_F that hold
    themselves, then the two branches of (k1, c17), then the fit without the band."""
    near = []
    for k, v in c.items():
        if not k.startswith("m7_") or v is None:
            continue
        e_, ft_, fc_, g_, h_ = (float(x) for x in k[3:].replace("_h", "_").split("_"))
        if abs(e_ - E) > 0.5 or abs(fc_ - f_c) > 0.01 or not valid(v, ft_, fc_, g_):
            continue
        near.append((abs(np.log(h_ / h)) + abs(ft_ - f_t) / f_t + abs(g_ - G_F) / G_F, (v["k1"], v["c17"], v["h0"])))
    yield from (q for _, q in sorted(near)[:3])
    yield from ((1.4e-4, 2.6, 60.0 * G_F), (4.7e-4, 0.33, 90.0 * G_F))
    try:
        yield m7_constants(E, f_t, f_c, G_F)
    except ValueError:
        return


def _alternate(E, f_t, f_c, G_F, h, k1, c17, h0):
    """k1, c17 by least squares on the two peaks at fixed h0, h0 by the root of the energy at fixed k1, c17, until h0
    holds to 0.1 per cent (at most eight times); ValueError when no h0 brings the energy to G_F."""
    for _ in range(8):
        res = lambda q: [(a - b) / b for a, b in zip(_peaks_band(E, q[0], q[1], f_c, h0, h), (f_t, f_c))]   # noqa: E731
        r = least_squares(res, [k1, c17], bounds=([2e-5, 0.05], [2e-3, 10.0]), x_scale=[1e-4, 1.0], diff_step=[0.01, 0.01], xtol=1e-7, ftol=1e-7)
        k1, c17 = (float(v) for v in r.x)
        h0n = float(np.exp(brentq(lambda lh: _energy_band(E, k1, c17, f_c, np.exp(lh), h, f_t, G_F) - G_F, np.log(1.0), np.log(5000.0), xtol=1e-4)))
        done = abs(h0n - h0) < 1e-3 * h0; h0 = h0n
        if done:
            break
    pt, pc = _peaks_band(E, k1, c17, f_c, h0, h)
    return dict(k1=k1, c17=c17, h0=h0, h=h, f_t=pt, f_c=pc, G_F=_energy_band(E, k1, c17, f_c, h0, h, f_t, G_F))


def _predicted(c, E, f_t, f_c, G_F, h, n=14):
    """A fit from the cached ones, the fast way (user, 2 Nov 2026: "why does it take so long to run?"): k1, c17, h0 by a local linear fit in the
    logarithms over the n cached fits of the same concrete nearest in f_t, G_F and band, then Newton steps on the peaks and the energy, each
    point about 0.7 s against about 45 s of _alternate. It holds to the same TOL by valid(), None when it does not: _alternate then runs."""
    rows = []
    for k, v in c.items():
        if not k.startswith("m7_") or v is None:
            continue
        e_, ft_, fc_, g_, h_ = (float(x) for x in k[3:].replace("_h", "_").split("_"))
        if abs(e_ - E) <= 0.5 and abs(fc_ - f_c) <= 0.01 and valid(v, ft_, fc_, g_):
            rows.append((ft_, g_, h_, v["k1"], v["c17"], v["h0"]))
    if len(rows) < 8:
        return None
    A = np.log(np.array(rows)); x0 = np.log([f_t, G_F, h])
    d = np.linalg.norm((A[:, :3] - x0) / np.array([0.1, 0.2, 0.5]), axis=1); idx = np.argsort(d)[:n]; w = 1.0 / (d[idx] + 0.05)
    y = np.linalg.lstsq(np.c_[np.ones(len(idx)), A[idx, :3] - x0] * w[:, None], A[idx, 3:] * w[:, None], rcond=None)[0][0]
    tgt = np.log([f_t, f_c, G_F])

    def point(q):
        k1, c17, h0 = (float(v) for v in np.exp(q))
        pt, pc = _peaks_band(E, k1, c17, f_c, h0, h)
        return dict(k1=k1, c17=c17, h0=h0, h=h, f_t=pt, f_c=pc, G_F=_energy_band(E, k1, c17, f_c, h0, h, f_t, G_F))
    logs = lambda v: np.log(np.maximum([v["f_t"], v["f_c"], v["G_F"]], 1e-12))   # noqa: E731  a point that lost its energy gives a large step, valid() refuses it
    try:
        v = point(y)
        if valid(v, f_t, f_c, G_F):
            return v
        J = np.column_stack([(logs(point(y + 0.01 * np.eye(3)[j])) - logs(v)) / 0.01 for j in range(3)])
        for _ in range(5):
            y = y - np.linalg.solve(J, logs(v) - tgt)
            if not np.all(np.isfinite(y)) or np.abs(y - np.log([2.9e-4, 0.5, 100.0])).max() > 5.0:   # left the range of the fits: _alternate takes over
                return None
            v = point(y)
            if valid(v, f_t, f_c, G_F):
                return v
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return None


def m7_band(E, f_t, f_c, G_F, h):
    """k1, c17, h0 of M7 such that the point AT THE BAND h (the crack band scaling on, as in the FE runs) has the
    uniaxial peaks f_t and f_c and dissipates G_F (docs/material_equivalence.md, user 30 Oct 2026: "all material
    parameters and caps should be identical or equivalent"); None when no start gives a fit that holds (G_F out of
    reach of f_t at h). Each start alternates the fit of k1, c17 and the root of h0 (_alternate); the first fit that
    holds to TOL is kept."""
    key = "m7_%.1f_%.4f_%.2f_%.5f_h%.1f" % (E, f_t, f_c, G_F, h)
    c = json.load(open(EQ_CACHE)) if EQ_CACHE.exists() else {}
    if key in c and (c[key] is None or valid(c[key], f_t, f_c, G_F)):
        return c[key]
    val = _predicted(c, E, f_t, f_c, G_F, h)
    for q in (_starts(c, E, f_t, f_c, G_F, h) if val is None else ()):
        try:
            v = _alternate(E, f_t, f_c, G_F, h, *q)
        except ValueError:                                 # no h0 brings the energy to G_F from this start
            continue
        if valid(v, f_t, f_c, G_F):
            val = v; break
    _save_eq(key, val)
    return val


def c2_compression(E, f_c, h, ref, nu=0.2):
    """Cementitious2's compression equivalent to M7's at the band h: the plastic strain eps_cp so that the peak lies at
    M7's strain eps_c1, f_c0 (onset of the nonlinearity) and w_d (crushing displacement) by least squares over M7's
    uniaxial curve to 40 per mille. ref: M7's constants (m7_band) whose compression is taken."""
    key = "c2c_%.1f_%.2f_h%.1f_k%.4e_c%.4f_h0%.2f" % (E, f_c, h, ref["k1"], ref["c17"], ref["h0"])
    c = json.load(open(EQ_CACHE)) if EQ_CACHE.exists() else {}
    if key in c:
        return c[key]
    from fesolver.cementitious2 import Cementitious2, uniaxial_response
    e = -np.linspace(0, 0.04, 201)[1:]
    sm = _uni(E, ref["k1"], ref["c17"], f_c, ref["h0"], h, e)
    i = int(np.argmin(sm)); eps_c1 = float(-e[i]); ecp = max(1e-5, eps_c1 - f_c / E)
    def curve(q):
        m = Cementitious2(E=E, nu=nu, ft=3.0, fc=-f_c, Gf=0.5, wd=-q[1], fc0=-q[0] * f_c, eps_cp=-ecp, fc_red=None, crush_kills_tension=False, band="volume")
        return uniaxial_response(m, e, h, h)[0]
    r = least_squares(lambda q: (curve(q) - sm) / f_c, [0.5, 1.0], bounds=([0.05, 0.02], [0.99, 50.0]), diff_step=[0.01, 0.01], xtol=1e-6, ftol=1e-6)
    sc = curve(r.x)
    val = dict(eps_c1=eps_c1, ecp=ecp, fc0=float(r.x[0] * f_c), wd=float(r.x[1]), h=h, rms=float(np.sqrt(np.mean((sc - sm) ** 2))),
               m7_peak=float(-sm.min()), c2_peak=float(-sc.min()))
    _save_eq(key, val)
    return val


def equivalent(E, f_t, f_c, G_F, h, c2=True):
    """Both laws at the band h with the same E, f_t, f_c, G_F: M7's constants (m7_band, None when G_F is out of reach
    of M7) and Cementitious2's compression equivalent to that M7 (c2_compression); where M7 cannot reach G_F,
    Cementitious2's compression is that of the M7 with the largest G_F it reaches (G_F lowered by 15 per cent steps)."""
    m = ref = m7_band(E, f_t, f_c, G_F, h); g = G_F
    while c2 and ref is None and g > 0.05:
        g = round(g * 0.85, 4); ref = m7_band(E, f_t, f_c, g, h)
    return dict(m7=m, c2=(c2_compression(E, f_c, h, ref) if (c2 and ref) else None))


def _eq_one(a):
    return a, equivalent(*a)


def mesh_args(E, f_t, f_c, G_F, law, kn):
    """The fits a run of law on a mesh with the knots kn needs: M7 at every knot; Cementitious2 the compression of the
    M7 at the mean knot (the middle one)."""
    if law == "c2":
        return [(E, f_t, f_c, G_F, kn[len(kn) // 2], True)]
    return [(E, f_t, f_c, G_F, h, False) for h in kn]


def _cached(a, c):
    """True when the fits of equivalent(*a) are all in the cache c."""
    E, f_t, f_c, G_F, h = a[:5]; c2 = a[5] if len(a) > 5 else True
    key = lambda g: "m7_%.1f_%.4f_%.2f_%.5f_h%.1f" % (E, f_t, f_c, g, h)   # noqa: E731  as in m7_band
    if key(G_F) not in c or not (c[key(G_F)] is None or valid(c[key(G_F)], f_t, f_c, G_F)):
        return False
    ref, g = c[key(G_F)], G_F
    while c2 and ref is None and g > 0.05:
        g = round(g * 0.85, 4)
        if key(g) not in c:
            return False
        ref = c[key(g)]
    return not (c2 and ref) or "c2c_%.1f_%.2f_h%.1f_k%.4e_c%.4f_h0%.2f" % (E, f_c, h, ref["k1"], ref["c17"], ref["h0"]) in c


def prepare(args, procs=9, on_progress=None):
    """equivalent() for every (E, f_t, f_c, G_F, h[, c2]) of args not in the cache, in parallel, one thread each (about
    0h08m00s each); on_progress(done, total) after each fit."""
    import os
    from multiprocessing import Pool
    c = json.load(open(EQ_CACHE)) if EQ_CACHE.exists() else {}
    args = [a for a in dict.fromkeys(tuple(a) for a in args) if not _cached(a, c)]
    if not args:
        return
    os.environ["OMP_NUM_THREADS"] = "1"
    groups = {}
    for a in args:                                        # the knots of one concrete: the middle one first, the others start from it
        groups.setdefault(a[:4], []).append(a)
    first = [sorted(g, key=lambda a: a[4])[len(g) // 2] for g in groups.values()]
    rest = [a for a in args if a not in first]
    n_done = 0
    for todo in (first, rest):
        if todo:
            with Pool(min(procs, len(todo))) as p:
                for _ in p.imap_unordered(_eq_one, todo, chunksize=1):
                    n_done += 1
                    if on_progress:
                        on_progress(n_done, len(args))


def band_grid():
    """The grid of the fitted bands [mm] (27 Nov 2026): FE_BAND_GRID, default 1.0. The knots were the bands of the mesh to 0.1 mm
    until 26 Nov 2026, so nearly every new mesh missed the cache of the fits and spent minutes fitting (150 s of the 152 s set-up of
    the Hex20R module quarter at l_e 40, up to 646 s on Hex20W): on a fixed grid that brackets the bands the fits of one mesh serve
    the next. FE_BAND_GRID=0.1 gives the knots of before."""
    return float(os.environ.get("FE_BAND_GRID", "1.0"))


def knots(nodes, tets, element=None):
    """The three bands at which M7's constants are fitted for a mesh: its smallest, mean and largest element band, the smallest
    rounded down, the largest up and the mean to the nearest point of the band grid (band_grid); every element takes the constants
    interpolated at its own band (m7_field). ``element`` "HEX20" for the swept mesh."""
    from fesolver import nonlinear as nl
    Lt = nl.element_bands(np.asarray(nodes, float), np.asarray(tets), element)
    g = band_grid()
    if g <= 0.1 + 1e-12:
        return sorted({round(float(Lt.min()), 1), round(float(Lt.mean()), 1), round(float(Lt.max()), 1)})
    snap = lambda v, f: round(f(float(v) / g) * g, 1)                # noqa: E731
    return sorted({snap(Lt.min(), np.floor), snap(Lt.mean(), np.round), snap(Lt.max(), np.ceil)})


def m7_field(E, f_t, f_c, G_F, bands, kn):
    """k1, c17, h0 for every element of band bands (arrays), interpolated linearly between the constants fitted at the
    knots kn, so that every element peaks at f_c and f_t and dissipates G_F at its own band (user, 30 Oct 2026: "it
    should peak at 89.5, you cant peak it above the concrete experiment"); None when a knot is out of reach."""
    q = [m7_band(E, f_t, f_c, G_F, h) for h in kn]
    if any(v is None for v in q):
        return None
    b = np.asarray(bands, float)
    return {k: np.interp(b, kn, [v[k] for v in q]) for k in ("k1", "c17", "h0")}


def mesh_band(nodes, tets, element=None):
    """The mean element band (6 V_e)^(1/3) of a mesh (V_e^(1/3) of a hexahedron) on the band grid (band_grid; 0.1 mm before 27 Nov
    2026): the band at which the equivalent constants hold, the middle knot."""
    from fesolver import nonlinear as nl
    g = band_grid()
    m = float(nl.element_bands(np.asarray(nodes, float), np.asarray(tets), element).mean())
    return round(m, 1) if g <= 0.1 + 1e-12 else round(round(m / g) * g, 1)


if __name__ == "__main__":
    E = json.load(open(HERE / "point_identification.json"))["c2"]["E_c"]
    k1, c17, h0 = m7_constants(E, float(sys.argv[1]) if len(sys.argv) > 1 else 3.0, 89.5, 0.164)
    print("M7: k1 %.4e, c17 %.4f, h0 %.2f mm; strengths %s, energy over %.0f mm %.4f N/mm" % (k1, c17, h0, _strengths(E, k1, c17, 89.5), H_REF, _energy(E, k1, c17, 89.5, h0)))
