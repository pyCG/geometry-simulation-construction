"""Statistics over the scan campaign -- NO plotting here (stats_plots.py).

Every scan is one observation of a panel: specimen i, epoch t (scan date),
location x on the module. The per-scan pipeline (scan_pipeline.py) turns a
raw STL into fields on the module (h_scan - h_analytical, d_pos) and into
scan-level numbers (Method-1 parameters, RMS). This module asks the
questions a quantitative researcher asks of such a panel:

    features              one row per scan: moments, robust scale, tails (P95/P99,
                          expected shortfall), exceedance probability with its CI
    variogram_table       spatial correlation of a field: nugget, sill, range
    method1_se            Method-1 standard errors, iid against spatial HAC (Conley)
    mean_field            the field shared by the modules of a batch: mean of the
                          module rows, its standard error, half-turn parts, recurrence
    pca                   modes of the module rows, parallel analysis against
                          independent spatially correlated fields
    variance_components   between-module vs within-module variance, ICC with its F
                          interval, %GRR, discordant pairs; empirical-Bayes shrinkage
    icc_field             the ICC at every grid node
    batch_summary         the batches described on module means, the dz step
    group_tests           batches compared on module means: exact permutation
                          tests, Welch interval, Hedges g, Benjamini-Hochberg
    epoch_tests           the paired change between two scans of a module:
                          90 % t interval, TOST equivalence and its smallest margin
    control_chart         the production sequence as an individuals / EWMA chart
    persistence           out-of-sample prediction of a later field: design, peers,
                          own earlier scan, shrinkage; field correlation
    parameter_correlation Method-1 parameters: formal and cross-sectional correlation

The fields are put on one plan grid (Nadaraya-Watson kernel average), so the
scans become rows of one matrix. The unit of replication is the module: the
row of a module is the mean of the rows of its scans, and batches are
described and compared by module means. Every grid and every expensive step
is cached in <campaign>/cache/stats/ and read again unless recalculate=True.
"""
import hashlib
import itertools
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

import scan_pipeline as sp

STATS_DIR = os.path.join(sp.CACHE_DIR, "stats")
os.makedirs(STATS_DIR, exist_ok=True)

#: plan grid step and Gaussian kernel bandwidth of the gridded fields (mm); a
#: node needs a kernel weight of MIN_W (about MIN_W points within one bandwidth)
GRID, BW, MIN_W = 20.0, 15.0, 3.0
#: tolerance of the exceedance probabilities, |field| > TOL_MM
TOL_MM = 2.0
#: equivalence margins of the TOST epoch test, per metric (units of the metric)
MARGINS = {"dh_mean": 0.5, "dh_p95": 0.5, "dh_std": 0.3, "wh_rms": 0.2, "w_rms": 0.2, "rms_m1": 0.2,
           "fit_a": 1.0, "fit_b": 2.0, "fit_c": 1.0, "fit_e_x": 1.0, "fit_e_y": 1.0,
           "fit_gamma": 0.3, "fit_h": 0.5, "scale": 0.002}
#: the scan-level numbers every test runs on
METRICS = ["dh_mean", "dh_p95", "dh_std", "wh_rms", "w_rms", "rms_m1",
           "fit_a", "fit_b", "fit_c", "fit_e_x", "fit_e_y", "fit_gamma", "fit_h", "scale"]
if not sp.FREE_SCALE:
    METRICS.remove("scale")             # the paper aligns rigidly: no free scale (sp.FREE_SCALE)
UNITS = {"fit_gamma": "deg", "scale": "-"}
#: the half-turn F about z in the statistics: False (the paper) = the floor fixes the orientation of every
#: scan (sp.COARSE_ALIGNMENT "floor"), so mean_field has no split mu+- / odd null and persistence no
#: half-turned null; True = both as before (former, for the half-turn chosen from the deviations)
HALF_TURN = False


def unit(metric):
    return UNITS.get(metric, "mm")


# ===================================================================
# caching
# ===================================================================

def _ref_tag(key):
    """Cache-name part of the reference a field is taken against (the cast
    module or the plain design); the Method-1 residual has none."""
    return "_cast" if sp.CAST and key in ("dh", "dpos", "wh", "w") else ""


def _sources(name):
    return [f for f in sp.cache_files(name) if os.path.exists(f)]


def _cached(path, compute, sources=(), recalculate=False):
    """Read `path` unless recalculate; else compute, write and return. A cache
    older than one of its sources is read with a warning."""
    if os.path.exists(path) and not recalculate:
        newer = [s for s in sources if os.path.getmtime(s) > os.path.getmtime(path)]
        if newer:
            print(f"WARNING: {os.path.basename(path)} is older than "
                  f"{', '.join(map(os.path.basename, newer))}; recalculate=True computes it again")
        with open(path, "rb") as f:
            return pickle.load(f)
    out = compute()
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


# ===================================================================
# the fields of one scan
# ===================================================================

def field(name, key):
    """(points, values) of one field of a scan.
    dh    h_scan - h_reference at the vertical columns (plan x, y), Sec. 4; the
          reference is the cast module (sp.CAST) or the plain design
    dpos  positioning d_pos against the same reference, thickness removed
          pointwise (plan x, y), Sec. 7
    e1    signed distance to the Method-1 surface (x, y, z), the fit residual"""
    r = sp._r(name)
    if key == "dh":
        P, v = sp.dh_field(r)
        return P[:, :2], v
    if key == "dpos":
        d, ok = sp.dpos_field(r)
        return r["pos_points"][ok, :2], d[ok]
    if key in ("wh", "w"):                                    # deviation of the upper, lower faces (Sec. 4.3)
        d, ok = (sp.wh_field if key == "wh" else sp.w_field)(r)
        return r["pos_points"][ok, :2], d[ok]
    if key == "e1":
        return method1_residual(name)
    raise KeyError(key)


def method1_residual(name, recalculate=False):
    """Signed distance of the cached 20 000 aligned points to the Method-1
    surface (the fitted parametric module)."""
    path = os.path.join(STATS_DIR, f"{name}_e1{sp.CACHE_TAG}.pkl")

    def compute():
        r = sp._r(name)
        mesh, *_ = sp.build_nominal_mesh(r["fit"]["fitted_kwargs"], kind=sp.KIND)
        d, _, _ = sp.deviation_field(r["sd_points"], mesh)
        return r["sd_points"], d
    return _cached(path, compute, _sources(name), recalculate)


def grid_nodes(step=GRID):
    """Plan grid over the design's footprint: xs, ys and the (n, 2) nodes."""
    lo, hi = sp.nominal_mesh.bounds[0, :2], sp.nominal_mesh.bounds[1, :2]
    xs = np.arange(np.ceil(lo[0] / step) * step, hi[0] + 1e-9, step)
    ys = np.arange(np.ceil(lo[1] / step) * step, hi[1] + 1e-9, step)
    X, Y = np.meshgrid(xs, ys)
    return xs, ys, np.column_stack([X.ravel(), Y.ravel()])


def gridded(name, key, step=GRID, bw=BW, min_w=MIN_W, recalculate=False):
    """Field `key` of a scan at the plan grid nodes, Nadaraya-Watson,
        f(x_k) = sum_i w_ik v_i / sum_i w_ik,   w_ik = exp(-|x_i - x_k|^2 / (2 bw^2)),
    NaN where sum_i w_ik < min_w (openings, edges, unscanned parts)."""
    path = os.path.join(STATS_DIR, f"{name}_{key}_g{step:g}_b{bw:g}_w{min_w:g}{_ref_tag(key)}{sp.CACHE_TAG}.pkl")

    def compute():
        xy, v = field(name, key)
        nodes = grid_nodes(step)[2]
        tree = cKDTree(xy)
        out = np.full(len(nodes), np.nan)
        for k, idx in enumerate(tree.query_ball_point(nodes, 3 * bw)):
            if not idx:
                continue
            w = np.exp(-((xy[idx] - nodes[k]) ** 2).sum(1) / (2 * bw ** 2))
            if w.sum() >= min_w:
                out[k] = (w * v[idx]).sum() / w.sum()
        return out
    return _cached(path, compute, _sources(name), recalculate)


def panel(modules=None, key="dh", coverage=0.85):
    """The scans of a set as rows of one matrix X (scans x grid nodes). Nodes
    observed in less than `coverage` of the scans are dropped; a missing entry
    of a kept node is filled with that node's mean over the scans (`filled`
    marks them)."""
    mods = sp.resolve(modules)
    nodes = grid_nodes()[2]
    M = np.vstack([gridded(m, key) for m in mods])
    keep = np.isfinite(M).mean(0) >= coverage
    M = M[:, keep]
    filled = ~np.isfinite(M)
    mu = np.nanmean(M, 0)
    M = np.where(filled, mu, M)
    return dict(scans=mods, key=key, nodes=nodes[keep], keep=keep, X=M, filled=filled)


def module_rows(P):
    """One row per module, the mean of the rows of its scans (two scans of one
    module are not two modules): (rows, module names, module of every scan)."""
    spec = np.array([sp.SCAN_REGISTRY.get(s, {}).get("specimen", s) for s in P["scans"]])
    mods = list(dict.fromkeys(spec))
    return np.vstack([P["X"][spec == m_].mean(0) for m_ in mods]), mods, spec


def half_turn_pairs(nodes):
    """The half-turn F about z maps the node (x, y) to (-x, -y). Returns (ia, ib),
    the indices of the nodes whose image is also a node and of their images, so
    (F v)[ia] = v[ib] for a field v on the nodes."""
    pos = {(round(float(x), 6), round(float(y), 6)): k for k, (x, y) in enumerate(nodes)}
    ia, ib = [], []
    for (x, y), k in pos.items():
        j = pos.get((round(-x, 6), round(-y, 6)))
        if j is not None:
            ia.append(k); ib.append(j)
    return np.array(ia, int), np.array(ib, int)


def refresh(modules=None, keys=("dh", "wh", "w"), recalculate=True):
    """Every per-scan cache of this module for the listed scans, under the
    current reference (sp.CAST): the gridded fields, the variograms, the
    Method-1 residual with its variogram and the Method-1 standard errors.
    The field caches against the cast module depend on sp.cast_reference() as
    well as on the scan, and no warning tells that they are stale after that
    reference has changed."""
    for n in sp.resolve(modules):
        for key in keys:
            gridded(n, key, recalculate=recalculate)
        variogram_table([n], "dh", recalculate=recalculate)
        method1_residual(n, recalculate=recalculate)
        variogram_table([n], "e1", order=None, recalculate=recalculate)
        method1_se(n, recalculate=recalculate)


# ===================================================================
# metadata and one row per scan
# ===================================================================

def meta(modules=None):
    """Specimen, group, scan date, age, epoch (0 = first scan of the specimen)
    and the production order of the specimen (rank of its first scan date)."""
    rows = []
    for n in sp.resolve(modules):
        s = sp.SCAN_REGISTRY.get(n, {})
        rows.append(dict(scan=n, label=sp.label(n), specimen=s.get("specimen", n),
                         group=s.get("group", ""), date=s.get("date"), age_d=sp.age_days(n)))
    df = pd.DataFrame(rows).set_index("scan")
    df["epoch"] = df.groupby("specimen")["date"].rank(method="first").fillna(1).astype(int) - 1
    first = df.groupby("specimen")["date"].min().fillna("")
    order = {sp_: k for k, sp_ in enumerate(sorted(first.index, key=lambda s: (first[s], s)))}
    df["order"] = df["specimen"].map(order)
    return df


def _wilson(k, n, z=1.96):
    """Wilson score interval of a binomial proportion k/n."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def describe(v, tol=TOL_MM):
    """Moments, robust scale, tails and the exceedance of one sample.
    MAD-sigma = 1.4826 median|v - median v| (= sigma for a normal sample);
    ES95 = E[v | v >= q95], the expected shortfall (CVaR) of the upper tail;
    P(|v| > tol) with its Wilson 95 % interval; Jarque-Bera on skew S and
    excess kurtosis K, JB = n/6 (S^2 + K^2/4)."""
    v = np.asarray(v, float)
    q95 = np.percentile(v, 95)
    k = int((np.abs(v) > tol).sum())
    lo, hi = _wilson(k, len(v))
    S, K = stats.skew(v), stats.kurtosis(v)
    return dict(n=len(v), mean=v.mean(), median=np.median(v), std=v.std(ddof=1),
                mad_sigma=1.4826 * np.median(np.abs(v - np.median(v))),
                skew=S, exkurt=K, p05=np.percentile(v, 5), p95=q95,
                p99=np.percentile(v, 99), es95=v[v >= q95].mean(),
                rms=np.sqrt((v ** 2).mean()),
                p_exceed=k / len(v), p_exceed_lo=lo, p_exceed_hi=hi,
                jb=len(v) / 6 * (S ** 2 + K ** 2 / 4))


_FEATURES = {}


def features(modules=None, tol=TOL_MM):
    """One row per scan: metadata, the pipeline's overview numbers, the
    description of the dh and dpos fields (dh_*, dpos_*), the Method-1
    parameters and, with sp.FREE_SCALE only, the free scale. Written to Output/scan_features<set>.csv."""
    mods = sp.resolve(modules)
    key = (tuple(mods), tol, tuple(id(sp.RESULTS.get(n)) for n in mods))
    if key in _FEATURES:
        return _FEATURES[key].copy()
    ov = sp.scan_overview_table(mods)
    df = meta(mods)
    for col in ("icp_rms", "rms_rigid", "rms_m1", "rms_m2",
                *[f"fit_{p}" for p in sp.PARAM_NAMES]):
        df[col] = ov[col]
    if sp.FREE_SCALE:
        df["scale"] = [sp._r(n)["scale"]["scale"] for n in mods]
    ref = sp.theta_reference()
    for p in sp.PARAM_NAMES:
        k = np.degrees(ref[p]) if p == "gamma" else ref[p]
        df[f"dfit_{p}"] = df[f"fit_{p}"] - k          # against the perfect cast (or theta_0)
    for key in ("dh", "wh", "w"):
        d = pd.DataFrame([describe(field(n, key)[1], tol) for n in mods], index=mods)
        df[[f"{key}_{c}" for c in d.columns]] = d.to_numpy()
    df.to_csv(os.path.join(sp.OUT, f"scan_features{sp.set_tag(mods)}.csv"))
    _FEATURES[key] = df
    return df.copy()


# ===================================================================
# spatial correlation
# ===================================================================

def _exp_model(r, c0, c1, ell):
    return c0 + c1 * (1 - np.exp(-r / ell))


def variogram(xy, v, rmax=300.0, nbins=30, nmax=3000, seed=0):
    """Empirical semivariogram gamma(r) = 1/2 E[(v_i - v_j)^2 | |x_i - x_j| ~ r]
    over the pairs of a subsample of nmax points, in nbins distance bins."""
    rng = np.random.default_rng(seed)
    if len(v) > nmax:
        idx = rng.choice(len(v), nmax, replace=False)
        xy, v = xy[idx], v[idx]
    d = pdist(xy)
    g = 0.5 * pdist(v[:, None], "sqeuclidean")
    edges = np.linspace(0, rmax, nbins + 1)
    b = np.digitize(d, edges) - 1
    ok = (b >= 0) & (b < nbins)
    cnt = np.bincount(b[ok], minlength=nbins)
    gam = np.bincount(b[ok], weights=g[ok], minlength=nbins) / np.maximum(cnt, 1)
    return 0.5 * (edges[1:] + edges[:-1]), gam, cnt


def fit_variogram(r, g, cnt):
    """Exponential model gamma(r) = c0 + c1 (1 - exp(-r/ell)), least squares
    weighted by the pair count: nugget c0 (variance at zero distance, the
    noise floor), partial sill c1, range ell (correlation exp(-r/ell))."""
    ok = cnt > 0
    p0 = [max(g[ok][0], 1e-3) * 0.5, max(g[ok].max(), 1e-3), 50.0]
    try:
        p, _ = curve_fit(_exp_model, r[ok], g[ok], p0=p0, sigma=1 / np.sqrt(cnt[ok]),
                         bounds=([0, 0, 1.0], [np.inf, np.inf, 1000.0]), maxfev=20000)
    except RuntimeError:
        p = np.array([np.nan] * 3)
    return dict(nugget=p[0], psill=p[1], range=p[2])


def detrend(xy, v, order=2):
    """Residual of a least-squares polynomial surface of the given order in the
    plan coordinates (order 2: 1, x, y, x^2, xy, y^2), so the variogram reads the
    small-scale structure about a scan's own large-scale shape (the dome)."""
    x, y = (xy[:, 0] / 400.0), (xy[:, 1] / 400.0)
    A = np.column_stack([x ** i * y ** (k - i) for k in range(order + 1) for i in range(k + 1)])
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ c


def variogram_table(modules=None, key="dh", order=2, recalculate=False):
    """Per scan: the empirical variogram of the field about its own polynomial
    trend of `order` (None = the raw field) and its exponential fit; nugget
    share c0 / (c0 + c1), practical range 3 ell (correlation down to 5 %), and
    the integral range A = 2 pi ell^2, the area one independent value covers."""
    rows, curves = [], {}
    for n in sp.resolve(modules):
        path = os.path.join(STATS_DIR, f"{n}_vario_{key}_o{order}{_ref_tag(key)}{sp.CACHE_TAG}.pkl")

        def compute():
            xy, v = field(n, key)
            if order is not None:
                v = detrend(xy, v, order)
            c = variogram(xy, v)
            return c, fit_variogram(*c)
        res = _cached(path, compute, _sources(n), recalculate)
        curves[n] = res[0]
        f = res[1]
        rows.append(dict(scan=n, **f, nugget_share=f["nugget"] / (f["nugget"] + f["psill"]),
                         practical_range=3 * f["range"],
                         integral_area_cm2=2 * np.pi * f["range"] ** 2 / 100))
    df = pd.DataFrame(rows).set_index("scan")
    df.attrs["curves"] = curves
    return df


#: Bartlett cutoffs L (mm) at which the spatial-HAC covariance is evaluated
HAC_CUTOFFS = (10, 25, 50, 100, 150, 200, 300)


#: the Jacobian of the standard errors (user, 28 Nov 2026: "for all points from 1 to 16 do it", point 12): "analytic" = the exact
#: Jacobian of the catalogue solid (waterbomb.symmetric.scan.fit_jacobian, dual numbers on the closed form, envelope theorem),
#: "central" = central differences of 0.05 mm / 1e-4 rad (former; 12-21 % off the exact Jacobian on the catalogue solid,
#: data/WB2-LC3/jacobian_check). Part of the cache name, so the former results stay on disk.
M1SE_JACOBIAN = "analytic"


def method1_se(name, n=4000, seed=0, recalculate=False):
    """Standard errors of the Method-1 parameters on n of the cached aligned
    points, with the fit's own residual e (unsigned distance to the fitted
    module) and a central-difference Jacobian J:
      iid        Cov = s^2 (J'J)^-1,  s^2 = sum e^2 / (n - p)
      spatial    Cov(L) = (J'J)^-1 Omega(L) (J'J)^-1,
                 Omega(L) = sum_i sum_j K(d_ij / L) e_i e_j J_i J_j',  K(u) = max(0, 1 - u)
                 (Conley's spatial HAC, Newey-West in space, Bartlett kernel);
                 evaluated at every cutoff of HAC_CUTOFFS, `L` = the practical
                 range 3 ell of the residual variogram (clipped to 25..300 mm).
    se_formal = the pipeline's iid SE on its 20 000 points."""
    jtag = "" if M1SE_JACOBIAN == "central" else "_jA"
    path = os.path.join(STATS_DIR, f"{name}_m1se_n{n}_s{seed}{sp.CACHE_TAG}{jtag}.pkl")

    def compute():
        r = sp._r(name)
        fk, free = r["fit"]["fitted_kwargs"], r["fit"]["free_params"]
        rng = np.random.default_rng(seed)
        P = r["sd_points"][rng.choice(len(r["sd_points"]), n, replace=False)]

        def res(x):
            kw = dict(fk)
            kw.update(zip(free, x))
            mesh, *_ = sp.build_nominal_mesh(kw, kind=sp.KIND)
            return mesh.nearest.on_surface(P)[1]
        x = np.array([fk[p] for p in free], float)
        e = res(x)
        if M1SE_JACOBIAN == "analytic":
            from waterbomb.symmetric.scan import fit_jacobian
            J = fit_jacobian(x, P, fk, list(free), kind=sp.KIND)
        else:
            J = np.empty((n, len(x)))
            for j, p in enumerate(free):
                h = 1e-4 if p == "gamma" else 0.05
                dx = np.zeros_like(x); dx[j] = h
                J[:, j] = (res(x + dx) - res(x - dx)) / (2 * h)
        vr = fit_variogram(*variogram(*method1_residual(name)))
        L = float(np.clip(3 * vr["range"], 25, 300)) if np.isfinite(vr["range"]) else 100.0
        cut = sorted(set(HAC_CUTOFFS) | {L})
        Binv = np.linalg.pinv(J.T @ J)
        s2 = (e ** 2).sum() / (n - len(x))
        S = J * e[:, None]
        Om = {c: np.zeros((len(x), len(x))) for c in cut}
        for i0 in range(0, n, 500):
            D = cdist(P[i0:i0 + 500], P)
            for c in cut:
                Om[c] += S[i0:i0 + 500].T @ (np.clip(1 - D / c, 0, None) @ S)
        se_L = {c: np.sqrt(np.clip(np.diag(Binv @ Om[c] @ Binv), 0, None)) for c in cut}
        return dict(params=list(free), cutoff=L, n=n, residual_range=vr["range"],
                    se_formal=np.asarray(r["fit"]["param_std"]),
                    se_iid=np.sqrt(np.diag(s2 * Binv)), se_hac=se_L[L], se_by_cutoff=se_L,
                    corr_formal=_corr(np.linalg.pinv(r["fit"]["result"].jac.T @ r["fit"]["result"].jac)),
                    cond=np.linalg.cond(J.T @ J / np.outer(np.linalg.norm(J, axis=0),
                                                           np.linalg.norm(J, axis=0))))
    return _cached(path, compute, _sources(name), recalculate)


def _corr(C):
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def se_table(modules=None, recalculate=False):
    """Per scan and parameter: formal, iid (n points) and spatial-HAC SE, and
    the inflation SE_hac / SE_iid (the square root of the design effect)."""
    rows = []
    for n in sp.resolve(modules):
        s = method1_se(n, recalculate=recalculate)
        for j, p in enumerate(s["params"]):
            k = 180 / np.pi if p == "gamma" else 1.0
            rows.append(dict(scan=n, param=p, cutoff_mm=s["cutoff"], se_formal=k * s["se_formal"][j],
                             se_iid=k * s["se_iid"][j], se_hac=k * s["se_hac"][j],
                             inflation=s["se_hac"][j] / s["se_iid"][j]))
    return pd.DataFrame(rows)


# ===================================================================
# common modes: PCA (EOF) of the fields
# ===================================================================

def _rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def mean_field(modules="E", key="dh", n_draw=2000, seed=0, first_casting=("E01", "E02", "E03"),
               others=("EK", "M")):
    """The field shared by the modules of a batch, from the module rows R
    (modules x nodes):
      mu        mean of the module rows, se = sd over the module rows / sqrt(I)
      mu_min    the minimum of mu, with the se at that node (mu_min_se)
      share_2se share of the nodes with |mu| > 2 se
      even, odd (only with HALF_TURN, former) the parts mu+- = (mu +- F mu) / 2 under the half-turn F,
                (x, y) -> (-x, -y), on the nodes whose image is also kept
                (ia, their images ib), with their RMS rms_even and rms_odd
      odd_null  RMS of the odd part of the mean when every module row is
                replaced by its half-turned row with probability 1/2 (n_draw
                draws), odd_null95 its 95th percentile: the half-turn of a
                module is set by a rule on its deviations, so mu- is identified
                only above this
      corr_castings  correlation of the mean fields of the modules of
                `first_casting` and of the other modules of the set
      corr      {batch: correlation of mu with the mean field of the module rows
                of that batch}, on the nodes kept in both panels."""
    P = panel(modules, key)
    R, mods, _ = module_rows(P)
    n = len(R)
    mu, se = R.mean(0), R.std(0, ddof=1) / np.sqrt(n)
    j = int(np.argmin(mu))
    first = np.isin(mods, first_casting)
    out = dict(P, modules=mods, rows=R, mu=mu, se=se, mu_min=float(mu[j]), mu_min_se=float(se[j]),
               mu_min_node=P["nodes"][j], share_2se=float(np.mean(np.abs(mu) > 2 * se)),
               corr_castings=(float(np.corrcoef(R[first].mean(0), R[~first].mean(0))[0, 1])
                              if first.any() and (~first).any() else np.nan), corr={})
    if HALF_TURN:
        # former: the split under the half-turn F, for orientations chosen from the deviations
        ia, ib = half_turn_pairs(P["nodes"])
        even, odd = 0.5 * (mu[ia] + mu[ib]), 0.5 * (mu[ia] - mu[ib])
        Ro = 0.5 * (R[:, ia] - R[:, ib])                     # odd part of every module row
        rng = np.random.default_rng(seed)
        null = np.array([_rms((sg[:, None] * Ro).mean(0)) for sg in rng.choice([-1.0, 1.0], (n_draw, n))])
        out.update(ia=ia, ib=ib, even=even, odd=odd, rms_even=_rms(even), rms_odd=_rms(odd),
                   odd_null=null, odd_null95=float(np.percentile(null, 95)))
    full = np.full(len(P["keep"]), np.nan)
    full[P["keep"]] = mu
    for g in others:
        Pg = panel(g, key)
        fg = np.full(len(Pg["keep"]), np.nan)
        fg[Pg["keep"]] = module_rows(Pg)[0].mean(0)
        ok = P["keep"] & Pg["keep"]
        out["corr"][g] = float(np.corrcoef(full[ok], fg[ok])[0, 1])
    return out


def _pca_null(R, nodes, lc, n_null, seed, path, recalculate=False):
    """Shares of the variance of the modes of n_null sets of independent Gaussian
    fields at the nodes: as many rows as R, correlation exp(-r / lc) between
    the nodes, scaled to the standard deviations of the nodes of R. Cached with
    a signature of R, lc and the draw, and computed again when that changes."""
    sig = hashlib.sha1(np.ascontiguousarray(np.round(R, 9)).tobytes()
                       + repr((round(float(lc), 6), n_null, seed)).encode()).hexdigest()
    if os.path.exists(path) and not recalculate:
        with open(path, "rb") as f:
            d = pickle.load(f)
        if d.get("signature") == sig:
            return d["shares"]
        print(f"{os.path.basename(path)}: the rows of the set have changed, the null is computed again")
    L = np.linalg.cholesky(np.exp(-cdist(nodes, nodes) / lc) + 1e-9 * np.eye(len(nodes)))
    sd = R.std(0, ddof=1)
    rng = np.random.default_rng(seed)
    shares = np.empty((n_null, min(R.shape)))
    for b in range(n_null):
        Z = (rng.standard_normal((len(R), len(nodes))) @ L.T) * sd
        v = np.linalg.svd(Z - Z.mean(0), compute_uv=False) ** 2
        shares[b] = v / v.sum()
    with sp._atomic(path) as f:
        pickle.dump(dict(signature=sig, shares=shares, lc=float(lc)), f)
    return shares


def pca(modules=None, key="dh", n_null=500, seed=0, recalculate=False):
    """Principal components of the centred module rows R - 1 mu' (one row per
    module, mu = the mean of the module rows): R_c = U S V', mode m = V[:, m] (a
    field), share S_m^2 / sum S^2. `scores` are those of every SCAN, its centred
    row projected on the modes, `module_scores` = U S those of the module rows.
    Parallel analysis against smooth fields: n_null sets of independent Gaussian
    fields at the kept nodes, as many rows as modules, with the correlation
    exp(-r / l_c), l_c the median fitted correlation length of the scans of the
    set (variogram_table), scaled to the observed standard deviations of the
    nodes. A mode counts when its share exceeds the 95th percentile of the share
    of the same rank (null95_share); k_sig = the number of leading modes that
    do. mode1_share = the share of each module in the variance of mode 1 (its
    squared score over the sum). `eigen` = S^2 / (I - 1) and `null95` =
    null95_share sum(eigen) keep the units of a variance."""
    P = panel(modules, key)
    R, mods, _ = module_rows(P)
    mu = R.mean(0)
    U, S, Vt = np.linalg.svd(R - mu, full_matrices=False)
    lam = S ** 2 / (len(R) - 1)
    share = lam / lam.sum()
    lc = float(variogram_table(P["scans"], key)["range"].median())
    tag = sp.set_tag(P["scans"])
    if len(tag) > 40:
        tag = "_" + hashlib.sha1(tag.encode()).hexdigest()[:10]
    path = os.path.join(STATS_DIR, f"pca_null_{key}{tag}_n{n_null}_s{seed}{_ref_tag(key)}{sp.CACHE_TAG}.pkl")
    null = _pca_null(R, P["nodes"], lc, n_null, seed, path, recalculate)
    thr = np.percentile(null, 95, axis=0)
    above = share > thr
    k_sig = len(above) if above.all() else int(np.argmin(above))
    # sign convention: a mode's mean loading is positive (thickening reads positive)
    sgn = np.sign(Vt.mean(1)); sgn[sgn == 0] = 1
    modes = Vt * sgn[:, None]
    ms = U * S * sgn
    return dict(P, modules=mods, rows=R, mu=mu, modes=modes, scores=(P["X"] - mu) @ modes.T,
                module_scores=ms, eigen=lam, share=share, null95_share=thr, null95=thr * lam.sum(),
                null_mean=null.mean(0) * lam.sum(), k_sig=k_sig, lc=lc,
                mode1_share=dict(zip(mods, ms[:, 0] ** 2 / (ms[:, 0] ** 2).sum())))


# ===================================================================
# variance components
# ===================================================================

def _anova1(y, g):
    """One-way random-effects ANOVA, unbalanced, method of moments:
    y_it = mu + b_i + e_it, b_i ~ (0, s_b^2), e_it ~ (0, s_w^2);
    MSW = sum (y_it - ybar_i)^2 / (N - k), MSB = sum n_i (ybar_i - ybar)^2 / (k - 1),
    n0 = (N - sum n_i^2 / N) / (k - 1), s_w^2 = MSW, s_b^2 = max(0, (MSB - MSW) / n0)."""
    a = _anova(y, g)
    return a["sb2"], a["sw2"]


def _anova(y, g):
    """The mean squares of _anova1 with n0 and the degrees of freedom."""
    y, g = np.asarray(y, float), np.asarray(g)
    labs, inv, n_i = np.unique(g, return_inverse=True, return_counts=True)
    k, N = len(labs), len(y)
    if N - k < 1 or k < 2:
        return dict(sb2=np.nan, sw2=np.nan, msb=np.nan, msw=np.nan, n0=np.nan, dof=(k - 1, N - k))
    m_i = np.bincount(inv, weights=y) / n_i
    msw = ((y - m_i[inv]) ** 2).sum() / (N - k)
    msb = (n_i * (m_i - y.mean()) ** 2).sum() / (k - 1)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    return dict(sb2=max(0.0, (msb - msw) / n0), sw2=msw, msb=msb, msw=msw, n0=n0, dof=(k - 1, N - k))


def icc_interval(msb, msw, n0, dof, level=0.95):
    """Interval of the ICC from F = MSB / MSW (Donner 1986),
        (F / F_hi - 1) / (F / F_hi + n0 - 1) <= ICC <= (F / F_lo - 1) / (F / F_lo + n0 - 1),
    with F_hi, F_lo the (1 +- level) / 2 quantiles of F(I - 1, N - I), clipped to [0, 1]."""
    if not np.isfinite(msw) or msw <= 0:
        return np.nan, np.nan
    F = msb / msw
    out = []
    for q in (0.5 + level / 2, 0.5 - level / 2):
        r = F / stats.f.ppf(q, *dof)
        out.append(float(np.clip((r - 1) / (r + n0 - 1), 0.0, 1.0)))
    return tuple(out)


def discordant_pairs(a, b):
    """Number of the pairs (i, j) of modules that two scans order differently:
    sign(a_i - a_j) != sign(b_i - b_j), a the first and b the second scans."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int(sum(np.sign(a[i] - a[j]) != np.sign(b[i] - b[j])
                   for i in range(len(a)) for j in range(i + 1, len(a))))


def variance_components(modules="E", metrics=METRICS, n_boot=2000, seed=0):
    """Per metric: between-module s_b and within-module s_w (rescan plus the
    change with age, so an upper bound of the measurement repeatability),
    ICC = s_b^2 / (s_b^2 + s_w^2), %GRR = 100 s_w / s_tot (gauge study: < 10 %
    good, > 30 % unusable), ndc = 1.41 s_b / s_w (distinct categories the
    measurement resolves, >= 5 wanted). icc_lo, icc_hi = the 95 % interval from
    F = MSB / MSW (icc_interval); icc_boot_lo, icc_boot_hi = the percentile
    interval of a cluster bootstrap (modules resampled with all their scans).
    `discordant` = the number of the pairs of rescanned modules that their two
    scans order differently, of attrs["n_pair_pairs"]. attrs["corr_c_ex"],
    attrs["corr_gamma_ex"] = the Pearson correlation between the module means
    of fit_c and fit_e_x and of fit_gamma and fit_e_x."""
    df = features(modules)
    pr = sp.epoch_pairs(df.index.tolist())
    spec = df["specimen"].to_numpy()
    uniq = np.unique(spec)
    rng = np.random.default_rng(seed)
    draws = [rng.choice(uniq, len(uniq), replace=True) for _ in range(n_boot)]
    rows = []
    for m in metrics:
        y = df[m].to_numpy(float)
        an = _anova(y, spec)
        sb2, sw2 = an["sb2"], an["sw2"]
        f_lo, f_hi = icc_interval(an["msb"], an["msw"], an["n0"], an["dof"])
        bs = []
        for d in draws:
            idx = np.concatenate([np.where(spec == s)[0] for s in d])
            lab = np.concatenate([[f"{s}#{k}"] * (spec == s).sum() for k, s in enumerate(d)])
            b2, w2 = _anova1(y[idx], lab)
            if np.isfinite(w2) and b2 + w2 > 0:
                bs.append(b2 / (b2 + w2))
        tot = sb2 + sw2
        rows.append(dict(metric=m, unit=unit(m), n_scans=len(y), n_specimens=len(uniq),
                         s_between=np.sqrt(sb2), s_within=np.sqrt(sw2),
                         icc=sb2 / tot if tot > 0 else np.nan, icc_lo=f_lo, icc_hi=f_hi,
                         F=an["msb"] / an["msw"] if an["msw"] > 0 else np.nan, n0=an["n0"],
                         icc_boot_lo=np.percentile(bs, 2.5) if bs else np.nan,
                         icc_boot_hi=np.percentile(bs, 97.5) if bs else np.nan,
                         grr_pct=100 * np.sqrt(sw2 / tot) if tot > 0 else np.nan,
                         ndc=1.41 * np.sqrt(sb2 / sw2) if sw2 > 0 else np.inf,
                         discordant=discordant_pairs([df.loc[a, m] for a, _ in pr],
                                                     [df.loc[b, m] for _, b in pr])))
    out = pd.DataFrame(rows).set_index("metric")
    mm = df.groupby("specimen")[["fit_c", "fit_e_x", "fit_gamma"]].mean()
    out.attrs.update(n_pairs=len(pr), n_pair_pairs=len(pr) * (len(pr) - 1) // 2,
                     corr_c_ex=float(np.corrcoef(mm["fit_c"], mm["fit_e_x"])[0, 1]),
                     corr_gamma_ex=float(np.corrcoef(mm["fit_gamma"], mm["fit_e_x"])[0, 1]))
    return out


def shrinkage(modules="E", metric="dh_mean"):
    """Empirical-Bayes (James-Stein type) estimate of each specimen's mean,
    theta_i = mu + B_i (ybar_i - mu),  B_i = s_b^2 / (s_b^2 + s_w^2 / n_i):
    a module seen once is pulled further to the group mean than one seen twice.
    attrs["once_pct"] = 100 (1 - B) of a module scanned once, the share of its
    distance to the batch mean that the predictor takes away."""
    df = features(modules)
    sb2, sw2 = _anova1(df[metric], df["specimen"])
    g = df.groupby("specimen")[metric].agg(["mean", "count"])
    mu = g["mean"].mean()
    g["B"] = sb2 / (sb2 + sw2 / g["count"])
    g["shrunk"] = mu + g["B"] * (g["mean"] - mu)
    g.attrs.update(mu=mu, s_between=np.sqrt(sb2), s_within=np.sqrt(sw2), metric=metric,
                   once_pct=100 * (1 - sb2 / (sb2 + sw2)) if sb2 + sw2 > 0 else np.nan)
    return g


def icc_field(modules="E", key="dh"):
    """ICC at every grid node over the specimens scanned twice: within variance
    from the pair differences, s_w^2(x) = mean_i (y_iB - y_iA)^2 / 2, total
    variance over all scans of the set, ICC(x) = 1 - s_w^2(x) / s_tot^2(x)."""
    P = panel(modules, key)
    pos = {s: k for k, s in enumerate(P["scans"])}
    pairs = [(pos[a], pos[b]) for a, b in sp.epoch_pairs(P["scans"])]
    D = np.array([P["X"][b] - P["X"][a] for a, b in pairs])
    sw2 = (D ** 2).mean(0) / 2
    st2 = P["X"].var(0, ddof=1)
    return dict(P, icc=1 - sw2 / st2, s_within=np.sqrt(sw2), s_total=np.sqrt(st2), n_pairs=len(pairs))


# ===================================================================
# tests between batches and between epochs
# ===================================================================

def _perm_p(a, b, n_mc=20000, seed=0):
    """Two-sided permutation p of the difference of means: exact over every
    split when there are at most n_mc of them, Monte Carlo otherwise."""
    z = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    n = len(a)
    tot = z.sum()
    from math import comb
    if comb(len(z), n) <= n_mc:
        cnt = tot_n = 0
        for idx in itertools.combinations(range(len(z)), n):
            s = z[list(idx)].sum()
            d = abs(s / n - (tot - s) / (len(z) - n))
            cnt += d >= obs - 1e-12
            tot_n += 1
        return cnt / tot_n
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_mc):
        p = rng.permutation(z)
        cnt += abs(p[:n].mean() - p[n:].mean()) >= obs - 1e-12
    return (cnt + 1) / (n_mc + 1)


def _hedges_g(a, b):
    sp2 = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    J = 1 - 3 / (4 * (len(a) + len(b)) - 9)
    return J * (a.mean() - b.mean()) / np.sqrt(sp2) if sp2 > 0 else np.nan


def _welch_interval(a, b, level=0.95):
    """Welch's interval of mean(a) - mean(b): t quantile with the
    Welch-Satterthwaite degrees of freedom on sqrt(s_a^2 / n_a + s_b^2 / n_b)."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return a.mean() - b.mean(), a.mean() - b.mean()
    nu = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    tq = stats.t.ppf(0.5 + level / 2, nu)
    d = a.mean() - b.mean()
    return d - tq * se, d + tq * se


def bh(p):
    """Benjamini-Hochberg q-values (false discovery rate) of a vector of p."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def specimen_means(modules=None, metrics=METRICS):
    """One row per specimen, the mean over its scans: the unit of replication
    (two scans of one module are not two modules)."""
    df = features(modules)
    g = df.groupby("specimen")
    out = g[metrics].mean()
    out["group"] = g["group"].first()
    out["n_scans"] = g.size()
    return out


def group_tests(modules=None, pairs=(("E", "M"), ("E", "EK"), ("M", "EK")), metrics=METRICS,
                n_boot=4000, seed=0, regroup=None):
    """Batch A against batch B on the module means, per metric: difference of
    means with Welch's 95 % interval ci_lo, ci_hi (no equal spreads assumed;
    boot_lo, boot_hi = the percentile bootstrap within each batch), Hedges g
    (standardised difference, small-sample corrected) with the Hedges-Olkin
    interval g +- 1.96 sqrt((nA + nB)/(nA nB) + g^2 / (2 (nA + nB))),
    Welch t p, exact permutation p, and q_bh = the Benjamini-Hochberg adjusted
    p of the permutation p over every (metric, pair). regroup, a dict
    {specimen: group}, replaces the batches of the registry, e.g. by casting."""
    sm = specimen_means(modules, metrics)
    if regroup is not None:
        sm["group"] = [regroup[s_] for s_ in sm.index]
    rng = np.random.default_rng(seed)
    rows = []
    for A, B in pairs:
        for m in metrics:
            a = sm.loc[sm["group"] == A, m].to_numpy(float)
            b = sm.loc[sm["group"] == B, m].to_numpy(float)
            if len(a) < 2 or len(b) < 2:
                continue
            ra = [rng.choice(a, len(a)) for _ in range(n_boot)]
            rb = [rng.choice(b, len(b)) for _ in range(n_boot)]
            boot = [x.mean() - y.mean() for x, y in zip(ra, rb)]
            g = _hedges_g(a, b)
            se_g = np.sqrt((len(a) + len(b)) / (len(a) * len(b)) + g ** 2 / (2 * (len(a) + len(b))))
            w_lo, w_hi = _welch_interval(a, b)
            rows.append(dict(metric=m, unit=unit(m), A=A, B=B, n_A=len(a), n_B=len(b),
                             mean_A=a.mean(), mean_B=b.mean(), diff=a.mean() - b.mean(),
                             ci_lo=w_lo, ci_hi=w_hi,
                             boot_lo=np.percentile(boot, 2.5), boot_hi=np.percentile(boot, 97.5),
                             hedges_g=g, g_lo=g - 1.96 * se_g, g_hi=g + 1.96 * se_g,
                             p_welch=stats.ttest_ind(a, b, equal_var=False).pvalue,
                             p_perm=_perm_p(a, b, seed=seed)))
    df = pd.DataFrame(rows)
    df["q_bh"] = bh(df["p_perm"])
    return df


def epoch_tests(modules="E", metrics=METRICS, margins=None, alpha=0.05, power=0.8):
    """Paired change later - earlier over the modules scanned twice, per metric:
    mean change dbar with ci_lo, ci_hi = its 1 - 2 alpha (90 %) t interval, n - 1
    dof, the interval that lies inside the margin exactly when the TOST passes
    at alpha (ci95_lo, ci95_hi = the 95 % one); paired t p, exact Wilcoxon
    signed-rank p (n = 5 cannot go below 0.0625), TOST equivalence p for
    |change| < margin (max of the two one-sided t tests; p < 0.05 = equivalent),
    min_margin = max(|ci_lo|, |ci_hi|), the smallest margin at which equivalence
    holds, max_abs = the largest absolute change of a single module, and the
    minimum detectable change at the given power,
    MDE = (t_{1-alpha/2} + t_{power}) s_d / sqrt(n).
    attrs: pairs, days (between the two scans of each pair, from the scan
    dates), n_equiv_fail = the number of the metrics with p_tost > alpha."""
    margins = {**MARGINS, **(margins or {})}
    df = features(modules)
    pr = sp.epoch_pairs(df.index.tolist())
    rows = []
    for m in metrics:
        d = np.array([df.loc[b, m] - df.loc[a, m] for a, b in pr], float)
        n = len(d)
        if n < 2:
            continue
        sd = d.std(ddof=1)
        se = sd / np.sqrt(n)
        tq = stats.t.ppf(1 - alpha / 2, n - 1)
        t1 = stats.t.ppf(1 - alpha, n - 1)
        lo, hi = d.mean() - t1 * se, d.mean() + t1 * se
        dlt = margins.get(m, np.nan)
        p_lo = stats.t.sf((d.mean() + dlt) / se, n - 1)       # H0: change <= -margin
        p_hi = stats.t.cdf((d.mean() - dlt) / se, n - 1)      # H0: change >= +margin
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_w = stats.wilcoxon(d, method="exact").pvalue if np.any(d != 0) else 1.0
        rows.append(dict(metric=m, unit=unit(m), n_pairs=n, mean_change=d.mean(), sd_change=sd,
                         ci_lo=lo, ci_hi=hi, ci95_lo=d.mean() - tq * se, ci95_hi=d.mean() + tq * se,
                         p_t=stats.ttest_1samp(d, 0).pvalue, p_wilcoxon=p_w,
                         margin=dlt, p_tost=max(p_lo, p_hi), min_margin=max(abs(lo), abs(hi)),
                         max_abs=np.abs(d).max(),
                         mde=(tq + stats.t.ppf(power, n - 1)) * se))
    out = pd.DataFrame(rows).set_index("metric")
    out.attrs["pairs"] = [(sp.label(a), sp.label(b)) for a, b in pr]
    import datetime as _dt
    out.attrs["days"] = [(_dt.date.fromisoformat(sp.SCAN_REGISTRY[b]["date"])
                          - _dt.date.fromisoformat(sp.SCAN_REGISTRY[a]["date"])).days for a, b in pr]
    out.attrs["n_equiv_fail"] = int((out["p_tost"] > alpha).sum()) if len(out) else 0
    return out


# ===================================================================
# the production sequence
# ===================================================================

def control_chart(modules="E", metric="dh_mean", lam=0.3, first_only=True):
    """Individuals chart over the production order (first scan of each specimen):
    centre xbar, moving range MR_t = |x_t - x_{t-1}|, sigma = MRbar / 1.128,
    limits xbar +- 3 sigma; EWMA z_t = lam x_t + (1 - lam) z_{t-1}, z_0 = xbar,
    limits xbar +- 3 sigma sqrt(lam / (2 - lam) (1 - (1 - lam)^(2t)))."""
    df = features(modules)
    if first_only:
        df = df[df["epoch"] == 0]
    df = df.sort_values(["order", "date"])
    x = df[metric].to_numpy(float)
    mr = np.abs(np.diff(x))
    sig = mr.mean() / 1.128
    xb = x.mean()
    z = np.empty_like(x)
    prev = xb
    for t, v in enumerate(x):
        prev = z[t] = lam * v + (1 - lam) * prev
    t = np.arange(1, len(x) + 1)
    w = 3 * sig * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
    out = pd.DataFrame(dict(label=df["label"], date=df["date"], x=x, ewma=z,
                            ewma_lo=xb - w, ewma_hi=xb + w), index=df.index)
    out["out_I"] = (x > xb + 3 * sig) | (x < xb - 3 * sig)
    out["out_ewma"] = (z > xb + w) | (z < xb - w)
    out.attrs.update(metric=metric, centre=xb, sigma=sig, ucl=xb + 3 * sig, lcl=xb - 3 * sig, lam=lam,
                     max_dev=float(np.abs(x - xb).max() / sig) if sig > 0 else np.nan)
    return out


# ===================================================================
# persistence: out-of-sample prediction of a later field
# ===================================================================

def persistence(modules="E", key="dh"):
    """For every specimen scanned twice, predict its later field y_B on the grid
    (leave that specimen out of everything estimated):
      design      y = 0
      peers       mu_-i, the mean field of the other specimens (one field each)
      own         y_A, the specimen's earlier field
      shrunk      mu_-i + rho (y_A - mu_-i), rho = ICC of the field mean
                  over the other pairs (a regression of B on A through the peers)
    RMSE and the out-of-sample R^2 against the peer forecast,
    R^2_oos = 1 - SSE_model / SSE_peers. Field correlation
    phi_i = corr(y_A - mu_-i, y_B - mu_-i) (attrs["ic"], also attrs["phi"]);
    null (attrs["ic_null"], attrs["phi_null"]): the same correlation between
    the deviations of two different modules, on the nodes whose image under
    the half-turn F is also kept, the larger of the values with the second
    module as it is and half-turned, since the alignment gives the second scan
    of a module the half-turn that agrees with the first."""
    P = panel(modules, key)
    X, scans = P["X"], P["scans"]
    pos = {s: k for k, s in enumerate(scans)}
    spec = np.array([sp.SCAN_REGISTRY[s]["specimen"] for s in scans])
    pairs = [(pos[a], pos[b]) for a, b in sp.epoch_pairs(scans)]

    def spec_mean(*excl):
        return np.mean([X[spec == s].mean(0) for s in np.unique(spec) if s not in excl], axis=0)

    rows, anom = [], {}
    for a, b in pairs:
        i = spec[a]
        mu = spec_mean(i)
        others = [(c, d) for c, d in pairs if spec[c] != i]
        num = sum(((X[c] - spec_mean(i, spec[c])) * (X[d] - spec_mean(i, spec[c]))).sum()
                  for c, d in others)
        den = sum(((X[c] - spec_mean(i, spec[c])) ** 2).sum() for c, d in others)
        rho = float(np.clip(num / den, 0, 1)) if den > 0 else 0.0
        yB = X[b]
        preds = dict(design=np.zeros_like(yB), peers=mu, own=X[a], shrunk=mu + rho * (X[a] - mu))
        sse_peer = ((yB - mu) ** 2).sum()
        for k, yh in preds.items():
            sse = ((yB - yh) ** 2).sum()
            rows.append(dict(specimen=i, model=k, rmse=np.sqrt(sse / len(yB)),
                             r2_oos=1 - sse / sse_peer, rho=rho))
        anom[i] = (X[a] - mu, yB - mu)
    df = pd.DataFrame(rows)
    ic = {i: np.corrcoef(u, v)[0, 1] for i, (u, v) in anom.items()}
    if HALF_TURN:
        # former: the larger of the correlations with the second module as it is and half-turned
        ia, ib = half_turn_pairs(P["nodes"])
        null = np.array([max(np.corrcoef(anom[i][0][ia], anom[j][1][ia])[0, 1],
                             np.corrcoef(anom[i][0][ia], anom[j][1][ib])[0, 1])
                         for i in anom for j in anom if i != j])
    else:
        # the floor fixes the orientation of every scan: the second module as it is
        null = np.array([np.corrcoef(anom[i][0], anom[j][1])[0, 1]
                         for i in anom for j in anom if i != j])
    df.attrs.update(ic=ic, ic_null=null, phi=ic, phi_null=null, n_nodes=X.shape[1])
    return df


# ===================================================================
# Method-1 parameters
# ===================================================================

def parameter_correlation(modules=None):
    """Two correlation matrices of the Method-1 parameters: formal, the mean
    over scans of the correlation implied by the fit, (J'J)^-1 scaled to unit
    diagonal (how the model trades parameters at one scan), and cross-sectional,
    Spearman over the scans of the fitted values (how they co-vary between
    modules)."""
    mods = sp.resolve(modules)
    formal = np.mean([_corr(np.linalg.pinv(sp._r(n)["fit"]["result"].jac.T
                                            @ sp._r(n)["fit"]["result"].jac)) for n in mods], axis=0)
    df = features(mods)[[f"fit_{p}" for p in sp.PARAM_NAMES]]
    cross = stats.spearmanr(df.to_numpy(float)).statistic
    names = list(sp.PARAM_NAMES)
    return (pd.DataFrame(formal, index=names, columns=names),
            pd.DataFrame(cross, index=names, columns=names))


def metric_correlation(modules=None, metrics=("dh_mean", "dh_std", "wh_rms", "w_rms", "rms_m1", "icp_rms",
                                              "fit_h", "fit_gamma", "scale")):
    """Spearman rank correlation of the scan-level numbers over the scans (the free scale only with
    sp.FREE_SCALE)."""
    metrics = [m for m in metrics if m != "scale" or sp.FREE_SCALE]
    df = features(modules)[list(metrics)]
    return df.corr(method="spearman")


# ===================================================================
# the headline numbers
# ===================================================================

def findings(modules=None, series="E"):
    """One row per question of the statistics section with its answer computed
    from the caches: statistic, value, 95 % interval where there is one, and
    the reading. Nothing here is typed by hand."""
    mods = sp.resolve(modules)
    S = [s for s in mods if s in sp.resolve(series)]
    rows = []

    def add(q, stat, v, lo=np.nan, hi=np.nan, reading=""):
        rows.append(dict(question=q, statistic=stat, value=v, ci_lo=lo, ci_hi=hi, reading=reading))

    gt = group_tests(mods, metrics=["dh_mean"])
    for _, g in gt.iterrows():
        add(f"thickness level, {g['A']} vs {g['B']}", "mean dh difference of specimen means (mm)",
            g["diff"], g["ci_lo"], g["ci_hi"], f"exact permutation p = {g['p_perm']:.3f}")
    pc = pca(mods, "dh", n_null=300)
    add("how many independent deviation patterns?", "share of mode 1 (all scans)", pc["share"][0],
        reading=f"{pc['k_sig']} mode(s) above the 95 % null of independent fields")
    pe_ = pca(S, "dh", n_null=300)
    add(f"... within the {series} series", "share of mode 1", pe_["share"][0],
        reading=f"{pe_['k_sig']} mode(s) above the 95 % null of independent fields")
    vt = variogram_table(mods, "dh")
    add("correlation length of dh (trend removed)", "median range ell (mm)", vt["range"].median(),
        vt["range"].quantile(0.1), vt["range"].quantile(0.9), "10-90 % of the scans as the interval")
    add("noise floor of dh", "median nugget sqrt(c0) (mm)", np.sqrt(vt["nugget"]).median(),
        reading="white-noise part of one column measurement")
    t = se_table(mods)
    for p in ("h", "gamma", "b"):
        r = t[t["param"] == p]
        add(f"is the formal SE of {p} right?", "median SE_hac / SE_formal", (r["se_hac"] / r["se_formal"]).median(),
            reading="> 1: the iid standard error understates the uncertainty")
    vc = variance_components(S, metrics=["dh_mean", "wh_rms", "w_rms", "fit_h", "fit_gamma"])
    for m, r in vc.iterrows():
        add(f"module or rescan? {m}", "ICC", r["icc"], r["icc_lo"], r["icc_hi"],
            f"%GRR {r['grr_pct']:.0f} %, ndc {r['ndc']:.1f}")
    et = epoch_tests(S, metrics=["dh_mean", "wh_rms", "w_rms", "fit_h"])
    for m, r in et.iterrows():
        add(f"change between epochs, {m}", f"mean change, {int(r['n_pairs'])} pairs ({unit(m)})",
            r["mean_change"], r["ci_lo"], r["ci_hi"],
            f"TOST p = {r['p_tost']:.3f} at +-{r['margin']:g}, detectable {r['mde']:.2f}")
    pe = persistence(S)
    ic = np.array(list(pe.attrs["ic"].values()))
    add("does a module keep its own deviation?", "mean IC same specimen", ic.mean(), ic.min(), ic.max(),
        f"null (different specimens) P95 = {np.percentile(pe.attrs['ic_null'], 95):+.2f}; min-max as interval")
    r2 = pe.groupby("model")["r2_oos"].mean()
    add("... out of sample", "R2_oos of the shrunk forecast vs peers", r2["shrunk"],
        reading=f"own earlier scan {r2['own']:+.2f}, design {r2['design']:+.2f}")
    cc = control_chart(S, "dh_mean")
    add("is production stable? (mean dh, first scans)", "points outside the 3-sigma limits",
        int(cc["out_I"].sum()), reading=f"EWMA signals {int(cc['out_ewma'].sum())} of {len(cc)}")
    f = features(S)
    add("share of the surface out of tolerance", f"median P(|dh| > {TOL_MM:g} mm), {series}",
        f["dh_p_exceed"].median(), f["dh_p_exceed"].min(), f["dh_p_exceed"].max(), "min-max over the scans")
    return pd.DataFrame(rows)


# ===================================================================
# the tolerance dz of the formwork
# ===================================================================

def dz_table(modules=None):
    """Per scan and facet (I ... VII) the median of dh against the plain design
    and against the cast module, and of d_pos raw and against the cast; plus the
    step = median over the dz facets - median over the others. Against the plain
    design a module cast exactly as the formwork says reads step = -dz, against
    the cast module 0."""
    dzf = list(sp.dz_facets())
    rows = []
    for n in sp.resolve(modules):
        r = sp._r(n)
        P, hz = r["hz_raw_points"], r["hz_raw_values"]
        lab = sp.facet_labels(P)
        lp = sp.facet_labels(r["pos_points"])
        whc, vwh = sp.wh_field(r)
        wc, vw = sp.w_field(r)
        row = dict(scan=n, label=sp.label(n), group=sp.SCAN_REGISTRY.get(n, {}).get("group", ""))
        for ref, h in (("plain", r["h_analytical"]), ("cast", r.get("h_cast"))):
            if h is None:
                continue
            d = hz - h
            ok = np.isfinite(d)
            on, off = ok & np.isin(lab, dzf), ok & (lab != "") & ~np.isin(lab, dzf)
            row[f"dh_step_{ref}"] = np.median(d[on]) - np.median(d[off])
            row[f"dh_on_{ref}"], row[f"dh_off_{ref}"] = np.median(d[on]), np.median(d[off])
            for f in sorted(set(lab[lab != ""])):
                row[f"dh_{ref}_{f}"] = np.median(d[ok & (lab == f)])
        for key_, d, v in (("wh", whc, vwh), ("w", wc, vw)):    # each face against S_0
            on, off = v & np.isin(lp, dzf), v & (lp != "") & ~np.isin(lp, dzf)
            row[f"{key_}_step_cast"] = np.median(d[on]) - np.median(d[off])
        rows.append(row)
    return pd.DataFrame(rows).set_index("scan")


#: the columns of module_table besides METRICS
_MODULE_COLS = ("dh_es95", "dh_p_exceed", "icp_rms", "dfit_h", "dfit_gamma")
_STEP_COLS = ("dh_step_plain", "dh_step_cast", "wh_step_cast", "w_step_cast")


def module_table(modules=None):
    """One row per module, the mean over its scans of the scan-level numbers
    (METRICS, ES95 and exceedance of dh, ICP RMS, dfit_h, dfit_gamma) and of
    the dz step of dz_table, with its batch and its number of scans."""
    f = features(modules)
    t = dz_table(modules)
    df = f[list(METRICS) + list(_MODULE_COLS)].join(t[[c for c in _STEP_COLS if c in t]])
    g = df.groupby(f["specimen"], sort=False)
    out = g.mean()
    out["group"] = f.groupby("specimen", sort=False)["group"].first()
    out["n_scans"] = g.size()
    return out


def batch_summary(modules=None):
    """One row per batch, on the module means of module_table: the mean, the
    lowest and the highest module mean of dh, the mean RMS d_pos, the mean
    ES95, the median exceedance, and the dz step against the plain design and
    against the cast module with its standard deviation over the modules and
    the 95 % t interval of its mean over them (I - 1 dof)."""
    mt = module_table(modules)
    rows = []
    for g, d in mt.groupby("group", sort=False):
        n = len(d)
        row = dict(group=g, n_modules=n, dh=d["dh_mean"].mean(), dh_lo=d["dh_mean"].min(),
                   dh_hi=d["dh_mean"].max(), wh=d["wh_rms"].mean(), w=d["w_rms"].mean(), es95=d["dh_es95"].mean(),
                   exceed=d["dh_p_exceed"].median(), dfit_h=d["dfit_h"].mean())
        for c in _STEP_COLS:
            if c not in d:
                continue
            k = c.replace("dh_step_", "step_")                    # step_plain, step_cast, wh_step_*, w_step_*
            sd = d[c].std(ddof=1) if n > 1 else np.nan
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            row.update({k: d[c].mean(), f"{k}_sd": sd, f"{k}_lo": d[c].mean() - half,
                        f"{k}_hi": d[c].mean() + half})
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")
