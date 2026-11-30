"""Figures of the statistics layer (scan_stats.py) -- NO computation here
beyond arranging what scan_stats returns. Same conventions as scan_plots:
coolwarm for every map (signed fields centred at zero), design black, house
red #cc071e / blue #00549f / orange #d55e00, batches M black circles, E blue
squares, EK red triangles. Every figure is saved to Output/ with the scan set
in the file name, never to the paper folder."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from scipy.stats import norm

import scan_pipeline as sp
import scan_plots as pl
import scan_stats as st

RED, BLUE, ORANGE, GREY = "#cc071e", "#00549f", "#d55e00", "#8899aa"
#: line colours of the specimens in the paired figures
SERIES = (BLUE, RED, ORANGE, "k", GREY, "#2a9d8f", "#7b3294")
STYLE = pl._BATCH_STYLE
LABELS = {"dh_mean": r"mean $\Delta h$", "dh_p95": r"P95 $\Delta h$", "dh_std": r"s($\Delta h$)",
          "dpos_rms": r"RMS $d_{\mathrm{pos}}$", "rms_m1": "RMS Method 1",
          "fit_a": r"$\hat a$", "fit_b": r"$\hat b$", "fit_c": r"$\hat c$", "fit_e_x": r"$\hat e_x$",
          "fit_e_y": r"$\hat e_y$", "fit_gamma": r"$\hat\gamma$", "fit_h": r"$\hat h$",
          "scale": r"free scale $\hat s$", "icp_rms": "ICP RMS"}
PSYM = {"a": "a", "b": "b", "c": "c", "e_x": "e_x", "e_y": "e_y", "gamma": r"\gamma", "h": "h"}


def _lab(m):
    return f"{LABELS.get(m, m)} ({st.unit(m)})"


def _outline(ax, color="0.35", lw=0.35):
    for poly in sp.faces_nom:
        pv = sp.X_nom[list(poly) + [poly[0]]]
        ax.plot(pv[:, 0], pv[:, 1], color=color, lw=lw, zorder=4)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _gridmap(ax, values, keep, norm, cmap="coolwarm"):
    xs, ys, nodes = st.grid_nodes()
    full = np.full(len(nodes), np.nan)
    full[keep] = values
    m = ax.pcolormesh(xs, ys, full.reshape(len(ys), len(xs)), cmap=cmap, norm=norm,
                      shading="nearest", rasterized=True, zorder=2)
    _outline(ax)
    return m


def _sym_norm(v):
    a = float(np.nanmax(np.abs(v))) or 1e-6
    return pl._div_norm(-a, a)


def _group_of(name):
    return sp.SCAN_REGISTRY.get(name, {}).get("group", "")


def _legend_groups(fig, groups, loc="outside lower center", extra=()):
    h = [Line2D([], [], ls="", marker=STYLE[g][1], color=STYLE[g][0], label=g)
         for g in STYLE if g in groups] + list(extra)
    fig.legend(handles=h, loc=loc, ncol=len(h), frameon=False, fontsize=10)


# ===================================================================
# the map of what is calculated
# ===================================================================

def _badge(ax, k, title, formula):
    """Step number and name in bold, the formula of what is computed under it,
    both above the panel."""
    n = formula.count("\n") + 1
    ax.set_title(formula, loc="left", fontsize=10.5, pad=5)
    ax.annotate(f"{k}  {title}", (0, 1), xycoords="axes fraction", xytext=(0, 12 + 15 * n),
                textcoords="offset points", fontsize=12.5, fontweight="bold", va="bottom")


def _arrow(fig, a, b, color="0.45"):
    """Arrow from panel a to panel b: sideways in a row (either direction),
    straight down between rows (same column)."""
    pa, pb = a.get_position(), b.get_position()
    if abs(pa.y0 - pb.y0) < 0.05:
        y = pa.y0 + pa.height / 2
        if pb.x0 > pa.x0:
            p0, p1 = (pa.x1 + 0.006, y), (pb.x0 - 0.006, y)
        else:
            p0, p1 = (pa.x0 - 0.006, y), (pb.x1 + 0.006, y)
    else:
        x = pa.x0 + pa.width / 2
        p0, p1 = (x, pa.y0 - 0.04), (x, pb.y1 + 0.075)
    fig.add_artist(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=18, color=color, lw=1.6))


def calculation_map(name="E01_20260924", modules=None):
    """The analysis as a map, drawn with the real numbers of one scan (rows 1-2)
    and of the scan set (row 3): what goes in, what is computed, what comes out.
    Every panel names the quantity and the formula; arrows give the order."""
    mods = sp.resolve(modules)
    r = sp._r(name)
    fig = plt.figure(figsize=(21, 17))
    gs = fig.add_gridspec(3, 4, left=0.045, right=0.985, top=0.885, bottom=0.04,
                          wspace=0.32, hspace=0.78)
    # snake: row 1 left to right, row 2 right to left, row 3 left to right
    cols = [[0, 1, 2, 3], [3, 2, 1, 0], [0, 1, 2, 3]]
    ax = [[fig.add_subplot(gs[i, cols[i][j]]) for j in range(4)] for i in range(3)]
    fig.suptitle(f"What the scan analysis calculates, in the order 1 to 12: rows 1-2 one scan "
                 f"({sp.label(name)}), row 3 all {len(mods)} scans", fontsize=16, x=0.045, y=0.985,
                 ha="left")
    for i, txt in enumerate(("1  one scan: geometry", "2  one scan: statistics",
                             "3  the campaign: panel statistics")):
        fig.text(0.006, [0.86, 0.555, 0.25][i], txt, rotation=90, va="top", fontsize=13, color="0.3")

    # 1 aligned points
    a = ax[0][0]
    P = r["sd_points"]
    a.scatter(P[:, 0], P[:, 1], c=P[:, 2], cmap="coolwarm", s=0.4, rasterized=True, zorder=2)
    _outline(a)
    _badge(a, 1, "scan aligned to the design",
           r"$\boldsymbol{p}_i=\boldsymbol{R}\boldsymbol{x}_i+\boldsymbol{t}$,  "
           r"$\min\sum_i d(\boldsymbol{p}_i,S_0)^2$ (ICP)" + "\n"
           f"ICP RMS {r['icp_rms']:.2f} mm, colour = z")

    # 2 Method 1
    a = ax[0][1]
    se = st.method1_se(name)
    ref = sp.theta_reference()
    th0 = np.array([ref[p] for p in se["params"]])
    th = np.array([r["fit"]["fitted_kwargs"][p] for p in se["params"]])
    y = np.arange(len(th))
    a.bar(y, 100 * (th - th0) / th0, color=GREY, width=0.6)
    a.errorbar(y, 100 * (th - th0) / th0, yerr=196 * se["se_hac"] / th0, fmt="none", ecolor=RED,
               capsize=3, lw=1.2)
    a.axhline(0, color="k", lw=0.8)
    a.set_xticks(y); a.set_xticklabels([f"${PSYM[p]}$" for p in se["params"]], fontsize=12)
    a.set_ylabel(r"$(\hat\theta-\theta_{\mathrm{ref}})/\theta_{\mathrm{ref}}$ (%)")
    _badge(a, 2, "Method 1: fitted design parameters",
           r"$\hat{\boldsymbol{\theta}}=\arg\min\sum_i d(\boldsymbol{p}_i,S(\boldsymbol{\theta}))^2$" + "\n"
           + ("ref = the fit to a perfect cast (dz); " if sp.CAST else "") + "red: 95 % HAC interval")

    # 3 dh field
    a = ax[0][2]
    xy, v = st.field(name, "dh")
    m = a.scatter(xy[:, 0], xy[:, 1], c=v, cmap="coolwarm", norm=_sym_norm(v), s=3,
                  rasterized=True, zorder=2)
    _outline(a)
    fig.colorbar(m, ax=a, shrink=0.8, label=r"$\Delta h$ (mm)", orientation="horizontal", pad=0.03)
    _badge(a, 3, r"thickness field $\Delta h$",
           r"$\Delta h(\boldsymbol{x})=h_{\mathrm{scan}}(\boldsymbol{x})-" + pl._href() + r"(\boldsymbol{x})$"
           + f"\n{len(v)} vertical columns")

    # 4 dpos field
    a = ax[0][3]
    xy2, v2 = st.field(name, "dpos")
    k = np.random.default_rng(0).choice(len(v2), min(20000, len(v2)), replace=False)
    m = a.scatter(xy2[k, 0], xy2[k, 1], c=v2[k], cmap="coolwarm", norm=_sym_norm(v2[k]), s=0.6,
                  rasterized=True, zorder=2)
    _outline(a)
    fig.colorbar(m, ax=a, shrink=0.8, label=r"$d_{\mathrm{pos}}$ (mm)", orientation="horizontal", pad=0.03)
    _badge(a, 4, r"positioning field $d_{\mathrm{pos}}$",
           r"$d_{\mathrm{pos}}=\frac{1}{2}(u_{\mathrm{up}}+u_{\mathrm{lo}})$, thickness removed pointwise"
           + f"\n{len(v2)} points")

    # 5 distribution
    a = ax[1][0]
    d = st.describe(v)
    a.hist(v, bins=60, color=GREY, density=True)
    for val, c, lab in ((d["mean"], "k", "mean"), (d["median"], BLUE, "median"),
                        (d["p95"], ORANGE, "P95"), (d["es95"], RED, "ES95")):
        a.axvline(val, color=c, lw=1.4, label=f"{lab} {val:+.2f}")
    a.axvspan(-st.TOL_MM, st.TOL_MM, color=BLUE, alpha=0.07, zorder=0)
    a.legend(fontsize=9, frameon=False, loc="upper left")
    a.set_xlabel(r"$\Delta h$ (mm)")
    _badge(a, 5, "distribution, tails, exceedance",
           r"ES$_{95}=\mathbb{E}[\Delta h\,|\,\Delta h\geq q_{95}]$,  "
           r"$P(|\Delta h|>\tau)$" + f" = {d['p_exceed']:.2f}\n"
           f"skew {d['skew']:+.2f}, excess kurtosis {d['exkurt']:+.2f}, shaded $|\\Delta h|\\leq\\tau$")

    # 6 variogram
    a = ax[1][1]
    vt = st.variogram_table([name], "dh")
    rr, g, cnt = vt.attrs["curves"][name]
    f = vt.loc[name]
    a.plot(rr, g, "o", color=BLUE, ms=4)
    x = np.linspace(0, rr.max(), 200)
    a.plot(x, st._exp_model(x, f["nugget"], f["psill"], f["range"]), color=RED, lw=1.5)
    a.axhline(f["nugget"], color="0.5", lw=0.8, ls="--")
    a.set_xlabel("distance r (mm)"); a.set_ylabel(r"$\gamma(r)$ (mm$^2$)")
    _badge(a, 6, "spatial correlation (variogram)",
           r"$\gamma(r)=\frac{1}{2}\mathbb{E}[(\Delta h_i-\Delta h_j)^2]$, "
           r"$c_0+c_1(1-e^{-r/\ell})$" + "\n"
           f"nugget $c_0$ {f['nugget']:.2f} mm$^2$, range $\\ell$ {f['range']:.0f} mm (trend removed)")

    # 7 standard errors
    a = ax[1][2]
    idx = [se["params"].index(p) for p in ("b", "e_y", "h", "gamma")]
    kk = np.arange(len(idx))
    conv = np.array([180 / np.pi if se["params"][j] == "gamma" else 1 for j in idx])
    for off, key, c, lab in ((-0.25, "se_formal", GREY, "formal, iid 20 000 pts"),
                             (0.0, "se_iid", BLUE, f"iid {se['n']} pts"),
                             (0.25, "se_hac", RED, f"spatial HAC, L = {se['cutoff']:.0f} mm")):
        a.bar(kk + off, se[key][idx] * conv, width=0.25, color=c, label=lab)
    a.set_yscale("log")
    a.set_xticks(kk); a.set_xticklabels([f"${PSYM[se['params'][j]]}$" for j in idx])
    a.set_ylabel("standard error (mm, deg)")
    a.legend(fontsize=8.5, frameon=False)
    _badge(a, 7, "how sure is the fit?",
           r"$\mathrm{Cov}=(J^\top J)^{-1}\Omega(J^\top J)^{-1}$, "
           r"$\Omega=\sum_{ij}K(d_{ij}/L)e_ie_jJ_iJ_j^\top$" + "\n"
           "correlated residuals: far fewer independent points")

    # 8 gridded row
    a = ax[1][3]
    P8 = st.panel(mods, "dh")
    row = P8["X"][P8["scans"].index(name)]
    m = _gridmap(a, row, P8["keep"], _sym_norm(row))
    fig.colorbar(m, ax=a, shrink=0.8, label=r"$\Delta h$ (mm)", orientation="horizontal", pad=0.03)
    _badge(a, 8, "the scan as one row of the panel",
           r"$X_{sk}=\sum_i w_{ik}\Delta h_i/\sum_i w_{ik}$, "
           r"$w_{ik}=e^{-|\boldsymbol{x}_i-\boldsymbol{x}_k|^2/2b^2}$" + "\n"
           f"{len(row)} nodes, {st.GRID:g} mm grid, b = {st.BW:g} mm")

    # 9 panel matrix
    a = ax[2][0]
    order = sorted(range(len(mods)), key=lambda i: (list(STYLE).index(_group_of(mods[i]))
                                                    if _group_of(mods[i]) in STYLE else 9, mods[i]))
    X = P8["X"][order]
    a.imshow(X, aspect="auto", cmap="coolwarm", norm=_sym_norm(X), interpolation="nearest")
    a.set_yticks(range(len(order))); a.set_yticklabels([sp.label(mods[i]) for i in order], fontsize=6.5)
    a.set_xlabel("grid node k")
    _badge(a, 9, r"panel $X$ (scans $\times$ nodes)",
           r"rows = scans $s$, columns = locations $k$" + "\n"
           "like a returns matrix: assets x dates")

    # 10 PCA
    a = ax[2][1]
    pc = st.pca(mods, "dh", n_null=200)
    m = _gridmap(a, pc["modes"][0], pc["keep"], _sym_norm(pc["modes"][0]))
    _badge(a, 10, "common mode 1 (PCA)",
           r"$X-\mathbf{1}\boldsymbol{\mu}^\top=U\Sigma V^\top$, mode = $V_{:,1}$" + "\n"
           f"{100 * pc['share'][0]:.0f} % of the variance, {pc['k_sig']} mode(s) above the permutation null")

    # 11 variance components
    a = ax[2][2]
    E = [s for s in mods if _group_of(s) == "E"]
    vc = st.variance_components(E, metrics=["dh_mean", "dpos_rms", "fit_h", "fit_gamma", "fit_e_y"],
                                n_boot=300)
    yy = np.arange(len(vc))[::-1]
    a.barh(yy, vc["icc"], color=BLUE, height=0.6)
    a.errorbar(vc["icc"], yy, xerr=[vc["icc"] - vc["icc_lo"], vc["icc_hi"] - vc["icc"]],
               fmt="none", ecolor="k", capsize=3)
    a.set_yticks(yy); a.set_yticklabels([LABELS[m] for m in vc.index])
    a.set_xlim(0, 1); a.set_xlabel("ICC")
    _badge(a, 11, "specimen or rescan? (E series)",
           r"$y_{it}=\mu+b_i+e_{it}$, ICC $=\sigma_b^2/(\sigma_b^2+\sigma_w^2)$" + "\n"
           "1 = the module differs, 0 = the rescan differs")

    # 12 persistence
    a = ax[2][3]
    pe = st.persistence(E)
    a.hist(pe.attrs["ic_null"], bins=12, color=GREY, label="different specimens (null)")
    for i, (s, v_) in enumerate(pe.attrs["ic"].items()):
        a.axvline(v_, color=RED, lw=1.6, label="same specimen, two epochs" if i == 0 else None)
    a.set_xlabel("information coefficient IC")
    a.legend(fontsize=9, frameon=False, loc="upper center")
    _badge(a, 12, "does the deviation persist?",
           r"IC $=\mathrm{corr}(\boldsymbol{y}_A-\boldsymbol{\mu}_{-i},\ \boldsymbol{y}_B-\boldsymbol{\mu}_{-i})$"
           + "\nout of sample: earlier scan predicts the later one")

    flat = [ax[i][j] for i in range(3) for j in range(4)]
    for a_, b_ in zip(flat[:-1], flat[1:]):
        _arrow(fig, a_, b_)
    pl._save(fig, "calculation_map", modules=mods)
    plt.show()


# ===================================================================
# the data
# ===================================================================

def campaign(modules=None):
    """The panel as it was collected: one line per specimen, one marker per
    scan at its scan date, the age at the scan written next to it."""
    df = st.meta(modules)
    df = df[df["date"].notna()]
    specs = sorted(df["specimen"].unique(), key=lambda s: (df[df.specimen == s]["date"].min(), s))
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(specs) + 1.6), constrained_layout=True)
    import datetime as dt
    for k, s in enumerate(specs):
        d = df[df.specimen == s].sort_values("date")
        t = [dt.date.fromisoformat(x) for x in d["date"]]
        c, mk = STYLE.get(d["group"].iloc[0], ("0.4", "o"))
        ax.plot(t, [k] * len(t), color=c, lw=1)
        for tt, (_, row) in zip(t, d.iterrows()):
            ax.plot(tt, k, marker=mk, color=c, mfc="none" if row["age_d"] == 0 else c, ms=7)
            if row["age_d"] is not None and np.isfinite(row["age_d"]):
                ax.annotate(f"d{int(row['age_d'])}", (tt, k), xytext=(5, 4), textcoords="offset points",
                            fontsize=8.5)
    ax.set_yticks(range(len(specs))); ax.set_yticklabels(specs)
    ax.invert_yaxis()
    ax.grid(axis="x", color="0.9")
    ax.set_xlabel("scan date")
    _legend_groups(fig, set(df["group"]), extra=[Line2D([], [], ls="", marker="s", mfc="none",
                                                        color="0.3", label="d0 (at demoulding)")])
    pl._save(fig, "stats_campaign", modules=modules)
    plt.show()


def distributions(modules=None, key="dh"):
    """The field of every scan as a distribution: box (quartiles), whiskers
    P05..P95, mean (dot), ES95 (cross); the tolerance band |field| <= TOL_MM
    shaded. Right: normal QQ of one scan per batch, the tails against the
    normal, standardised by the robust MAD-sigma."""
    mods = sp.resolve(modules)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 0.3 * len(mods) + 2.5), constrained_layout=True,
                               gridspec_kw=dict(width_ratios=[2.2, 1]))
    yy = np.arange(len(mods))[::-1]
    shown = {}
    for y, n in zip(yy, mods):
        v = st.field(n, key)[1]
        d = st.describe(v)
        c, mk = STYLE.get(_group_of(n), ("0.4", "o"))
        q1, q3 = np.percentile(v, [25, 75])
        a.plot([d["p05"], d["p95"]], [y, y], color=c, lw=1)
        a.add_patch(plt.Rectangle((q1, y - 0.3), q3 - q1, 0.6, fc="none", ec=c, lw=1.2))
        a.plot(d["median"], y, "|", color=c, ms=12)
        a.plot(d["mean"], y, marker=mk, color=c, ms=5)
        a.plot(d["es95"], y, "x", color=c, ms=6)
        shown.setdefault(_group_of(n), (n, v, d))
    a.axvspan(-st.TOL_MM, st.TOL_MM, color=BLUE, alpha=0.07)
    a.axvline(0, color="k", lw=0.7)
    a.set_yticks(yy); a.set_yticklabels([sp.label(n) for n in mods], fontsize=9)
    sym = r"\Delta h" if key == "dh" else r"d_{\mathrm{pos}}"
    a.set_xlabel(f"${sym}$ (mm)")
    a.grid(axis="x", color="0.92")
    for g, (n, v, d) in shown.items():
        z = np.sort((v - d["median"]) / d["mad_sigma"])
        q = np.sort(np.random.default_rng(0).choice(len(z), min(len(z), 3000), replace=False))
        th = norm.ppf((q + 0.5) / len(z))
        b.plot(th, z[q], ls="", marker=STYLE.get(g, ("0.4", "o"))[1], ms=2.5,
               color=STYLE.get(g, ("0.4", "o"))[0], label=f"{sp.label(n)}  K = {d['exkurt']:+.1f}")
    lim = [-4, 4]
    b.plot(lim, lim, color="0.5", lw=0.8, ls="--")
    b.set_xlim(lim)
    b.set_xlabel("normal quantile"); b.set_ylabel(f"(${sym}$ - median) / MAD-sigma")
    b.legend(fontsize=9, frameon=False)
    extra = [Line2D([], [], ls="", marker="x", color="0.3", label="ES95"),
             Line2D([], [], ls="", marker="|", color="0.3", ms=10, label="median"),
             plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=0.1, label=f"|{key}| <= {st.TOL_MM:g} mm")]
    _legend_groups(fig, {_group_of(n) for n in mods}, extra=extra)
    pl._save(fig, f"stats_distribution_{key}", modules=mods)
    plt.show()


def spatial(modules=None):
    """Variograms of every scan: the thickness field about its own quadratic
    trend (left) and the Method-1 residual (middle), thin lines per scan, the
    exponential fit of the median curve bold; right, the fitted nugget against
    the range, one marker per scan."""
    mods = sp.resolve(modules)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    tabs = {}
    for a, (key, order, title) in zip(axs[:2], (("dh", 2, r"$\Delta h$ about its quadratic trend"),
                                               ("e1", None, "Method-1 residual $e$"))):
        vt = st.variogram_table(mods, key, order=order)
        tabs[key] = vt
        G = []
        for n in mods:
            rr, g, cnt = vt.attrs["curves"][n]
            a.plot(rr, g, color=STYLE.get(_group_of(n), ("0.4",))[0], lw=0.6, alpha=0.6)
            G.append(g)
        med = np.median(G, axis=0)
        f = st.fit_variogram(rr, med, np.ones_like(med))
        x = np.linspace(0, rr.max(), 200)
        a.plot(x, st._exp_model(x, f["nugget"], f["psill"], f["range"]), color="k", lw=2,
               label=f"median: $c_0$ {f['nugget']:.2f}, $c_1$ {f['psill']:.2f} mm$^2$, "
                     f"$\\ell$ {f['range']:.0f} mm")
        a.set_title(title, fontsize=12)
        a.set_xlabel("distance r (mm)"); a.set_ylabel(r"$\gamma(r)$ (mm$^2$)")
        a.legend(fontsize=9, frameon=False, loc="lower right")
    a = axs[2]
    for key, mk_fill in (("dh", True), ("e1", False)):
        vt = tabs[key]
        for n in mods:
            c, mk = STYLE.get(_group_of(n), ("0.4", "o"))
            a.plot(vt.loc[n, "range"], vt.loc[n, "nugget"], marker=mk, ls="",
                   color=c, mfc=c if mk_fill else "none", ms=6)
    a.set_xscale("log")
    a.set_xlabel(r"range $\ell$ (mm)"); a.set_ylabel(r"nugget $c_0$ (mm$^2$)")
    a.set_title(r"filled $\Delta h$, hollow Method-1 residual", fontsize=12)
    _legend_groups(fig, {_group_of(n) for n in mods})
    pl._save(fig, "stats_variograms", modules=mods)
    plt.show()


def standard_errors(modules=None, specimen_set="E"):
    """Left: four uncertainties of each Method-1 parameter, median over the
    scans, log scale: formal iid SE, spatial-HAC SE, the within-specimen spread
    s_w of two scans of one module and the between-specimen spread s_b (E
    series). Right: the HAC SE against the kernel cutoff L, normalised by the
    iid SE (the square root of the design effect)."""
    mods = sp.resolve(modules)
    t = st.se_table(mods)
    vc = st.variance_components(specimen_set, metrics=[f"fit_{p}" for p in sp.PARAM_NAMES], n_boot=200)
    params = list(sp.PARAM_NAMES)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True)
    x = np.arange(len(params))
    med = t.groupby("param")[["se_formal", "se_hac"]].median().loc[params]
    for off, vals, c, lab in ((-0.3, med["se_formal"], GREY, "formal (iid, fit's 20 000 points)"),
                              (-0.1, med["se_hac"], RED, "spatial HAC"),
                              (0.1, vc["s_within"].to_numpy(), BLUE, r"$s_w$: rescan of one module"),
                              (0.3, vc["s_between"].to_numpy(), "k", r"$s_b$: module to module")):
        a.bar(x + off, vals, width=0.2, color=c, label=lab)
    a.set_yscale("log")
    a.set_xticks(x); a.set_xticklabels([f"${PSYM[p]}$" for p in params])
    a.set_ylabel(r"1 s.d. (mm; $\gamma$ in deg)")
    a.legend(fontsize=9, frameon=False)
    for p_i, p in enumerate(params):
        vals = []
        for n in mods:
            s = st.method1_se(n)
            j = s["params"].index(p)
            cut = sorted(s["se_by_cutoff"])
            vals.append([s["se_by_cutoff"][c][j] / s["se_iid"][j] for c in cut if c in st.HAC_CUTOFFS])
        cut = [c for c in sorted(st.method1_se(mods[0])["se_by_cutoff"]) if c in st.HAC_CUTOFFS]
        b.plot(cut, np.median(vals, axis=0), marker="o", ms=4, label=f"${PSYM[p]}$",
               color=plt.get_cmap("coolwarm")(p_i / (len(params) - 1)))
    b.axhline(1, color="0.5", lw=0.8, ls="--")
    b.set_xlabel("Bartlett cutoff L (mm)"); b.set_ylabel(r"SE$_{\mathrm{HAC}}$ / SE$_{\mathrm{iid}}$")
    b.legend(fontsize=9, frameon=False, ncol=2)
    pl._save(fig, "stats_standard_errors", modules=mods)
    plt.show()


# ===================================================================
# common modes and variance components
# ===================================================================

def pca_modes(modules=None, key="dh", n_modes=3):
    """Top: the mean field mu and the first n_modes modes, each on its own
    symmetric scale (a mode has unit norm, its sign is free; positive mean
    loading = thickening). Bottom: eigenvalue share against Horn's 95 %
    permutation null, and the scores of the scans on modes 1 and 2."""
    mods = sp.resolve(modules)
    pc = st.pca(mods, key)
    fig = plt.figure(figsize=(4.2 * (n_modes + 1), 10))
    gs = fig.add_gridspec(2, n_modes + 1, height_ratios=[1.35, 1], hspace=0.3, wspace=0.25,
                          left=0.04, right=0.98, top=0.95, bottom=0.08)
    sym = r"\Delta h" if key == "dh" else r"d_{\mathrm{pos}}"
    a = fig.add_subplot(gs[0, 0])
    m = _gridmap(a, pc["mu"], pc["keep"], _sym_norm(pc["mu"]))
    fig.colorbar(m, ax=a, shrink=0.7, label=f"${sym}$ (mm)")
    a.set_title(r"mean field $\boldsymbol{\mu}$", fontsize=12)
    for k in range(n_modes):
        a = fig.add_subplot(gs[0, k + 1])
        _gridmap(a, pc["modes"][k], pc["keep"], _sym_norm(pc["modes"][k]))
        a.set_title(f"mode {k + 1}: {100 * pc['share'][k]:.1f} % of the variance", fontsize=12)
    a = fig.add_subplot(gs[1, : (n_modes + 1) // 2])
    kk = np.arange(1, min(10, len(pc["share"])) + 1)
    a.bar(kk, 100 * pc["share"][: len(kk)], color=BLUE, label="eigenvalue share")
    a.plot(kk, 100 * pc["null95"][: len(kk)] / pc["eigen"].sum(), "o-", color=RED, ms=4,
           label="95 % permutation null (Horn)")
    a.set_xlabel("mode"); a.set_ylabel("share of the variance (%)")
    a.legend(fontsize=9, frameon=False)
    a.set_title(f"{pc['k_sig']} mode(s) above the noise", fontsize=12)
    a = fig.add_subplot(gs[1, (n_modes + 1) // 2:])
    for s_, n in zip(pc["scores"], pc["scans"]):
        c, mk = STYLE.get(_group_of(n), ("0.4", "o"))
        a.plot(s_[0], s_[1], marker=mk, color=c, ls="")
        a.annotate(sp.label(n), (s_[0], s_[1]), xytext=(3, 3), textcoords="offset points", fontsize=7.5)
    a.axhline(0, color="0.7", lw=0.7); a.axvline(0, color="0.7", lw=0.7)
    a.set_xlabel("score on mode 1 (mm)"); a.set_ylabel("score on mode 2 (mm)")
    _legend_groups(fig, {_group_of(n) for n in mods}, loc="lower right")
    pl._save(fig, f"stats_pca_{key}", modules=mods)
    plt.show()


def variance_figure(modules="E", key="dh"):
    """Left: ICC of every scan-level number with its cluster-bootstrap 95 %
    interval, and %GRR (top axis, the gauge-study verdict lines at 10 % and
    30 %). Middle: the ICC at every node of the field. Right: empirical-Bayes
    shrinkage of the specimen means of mean dh."""
    vc = st.variance_components(modules)
    icf = st.icc_field(modules, key)
    sh = st.shrinkage(modules, "dh_mean")
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.6), constrained_layout=True,
                            gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    a = axs[0]
    yy = np.arange(len(vc))[::-1]
    a.barh(yy, vc["icc"], color=BLUE, height=0.6, label="ICC")
    a.errorbar(vc["icc"], yy, xerr=[vc["icc"] - vc["icc_lo"], vc["icc_hi"] - vc["icc"]],
               fmt="none", ecolor="k", capsize=2.5, lw=0.9)
    a.set_yticks(yy); a.set_yticklabels([LABELS.get(m, m) for m in vc.index])
    a.set_xlim(0, 1); a.set_xlabel(r"ICC $=\sigma_b^2/(\sigma_b^2+\sigma_w^2)$")
    a2 = a.twiny()
    a2.plot(vc["grr_pct"], yy, "D", color=ORANGE, ms=5, label="%GRR")
    for v in (10, 30):
        a2.axvline(v, color=ORANGE, lw=0.8, ls=":")
    a2.set_xlim(0, 100); a2.set_xlabel(r"%GRR $=100\,\sigma_w/\sigma_{\mathrm{tot}}$", color=ORANGE)
    a.set_title(f"{vc['n_specimens'].iloc[0]} specimens, {vc['n_scans'].iloc[0]} scans", fontsize=12,
                pad=34)
    a = axs[1]
    m = _gridmap(a, icf["icc"], icf["keep"], pl._div_norm(min(-0.2, np.nanmin(icf["icc"])), 1.0))
    fig.colorbar(m, ax=a, shrink=0.8, label="ICC at the node")
    a.set_title(f"ICC of $\\Delta h$ per location ({icf['n_pairs']} pairs)", fontsize=12)
    a = axs[2]
    mu = sh.attrs["mu"]
    ys = np.arange(len(sh))[::-1]
    a.axvline(mu, color="0.5", lw=0.8, ls="--", label=f"group mean {mu:+.2f}")
    for y, (s, row) in zip(ys, sh.iterrows()):
        a.annotate("", (row["shrunk"], y), (row["mean"], y),
                   arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1))
        a.plot(row["mean"], y, "o", color=BLUE, mfc="none" if row["count"] == 1 else BLUE)
        a.plot(row["shrunk"], y, "s", color=RED, ms=5)
    a.set_yticks(ys); a.set_yticklabels([f"{s} (n={int(c)})" for s, c in zip(sh.index, sh["count"])])
    a.set_xlabel(r"mean $\Delta h$ (mm)")
    a.set_title(r"empirical Bayes: $\hat\theta_i=\mu+B_i(\bar y_i-\mu)$", fontsize=12)
    a.legend(handles=[Line2D([], [], ls="", marker="o", color=BLUE, label="specimen mean"),
                      Line2D([], [], ls="", marker="s", color=RED, label="shrunk")],
             fontsize=9, frameon=False, loc="lower right")
    pl._save(fig, "stats_variance_components", modules=modules)
    plt.show()


# ===================================================================
# tests
# ===================================================================

def group_forest(modules=None):
    """Forest plot: Hedges g of every metric for each batch pair with its
    Hedges-Olkin 95 % interval; filled = BH q < 0.10, hollow otherwise; the exact
    permutation p written at the right."""
    gt = st.group_tests(modules)
    pairs = list(dict.fromkeys(zip(gt["A"], gt["B"])))
    fig, axs = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 0.42 * len(st.METRICS) + 1.8),
                            sharey=True, constrained_layout=True, squeeze=False)
    for a, (A, B) in zip(axs[0], pairs):
        d = gt[(gt["A"] == A) & (gt["B"] == B)].set_index("metric").reindex(st.METRICS)
        yy = np.arange(len(d))[::-1]
        for y, (m, row) in zip(yy, d.iterrows()):
            if not np.isfinite(row["hedges_g"]):
                continue
            sig = row["q_bh"] < 0.10
            a.plot([row["g_lo"], row["g_hi"]], [y, y], color="k", lw=1)
            a.plot(row["hedges_g"], y, "o", color=RED if sig else "k", mfc=RED if sig else "none", ms=6)
            a.annotate(f"p = {row['p_perm']:.3f}", (1.0, y), xycoords=("axes fraction", "data"),
                       xytext=(-2, 7), textcoords="offset points", va="center", ha="right",
                       fontsize=8, color="0.35")
        a.axvline(0, color="0.5", lw=0.8)
        a.set_title(f"{A} - {B}  (n = {int(d['n_A'].max())} vs {int(d['n_B'].max())} specimens)",
                    fontsize=12)
        a.set_xlabel("Hedges g")
        a.set_yticks(yy); a.set_yticklabels([LABELS.get(m, m) for m in d.index])
    fig.legend(handles=[Line2D([], [], ls="", marker="o", color=RED, label="BH q < 0.10"),
                        Line2D([], [], ls="", marker="o", mfc="none", color="k", label="q >= 0.10")],
               loc="outside lower center", ncol=2, frameon=False)
    pl._save(fig, "stats_group_tests", modules=modules)
    plt.show()


def epoch_figure(modules="E", metrics=("dh_mean", "dh_p95", "dpos_rms", "rms_m1", "fit_h", "fit_gamma")):
    """Top: earlier against later scan per specimen (slope lines). Bottom: the
    mean change with its 95 % t interval against the equivalence band +-margin
    (TOST: interval inside the band = no change at that margin) and the
    minimum detectable change at 80 % power."""
    et = st.epoch_tests(modules, metrics=list(metrics))
    df = st.features(modules)
    pr = sp.epoch_pairs(df.index.tolist())
    fig, axs = plt.subplots(2, len(metrics), figsize=(2.9 * len(metrics), 8), constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[1.4, 1]))
    for j, m in enumerate(metrics):
        a = axs[0, j]
        for k, (A, B) in enumerate(pr):
            c = SERIES[k % len(SERIES)]
            a.plot([0, 1], [df.loc[A, m], df.loc[B, m]], "o-", color=c, ms=4,
                   label=sp.SCAN_REGISTRY[A]["specimen"] if j == 0 else None)
        a.set_xticks([0, 1]); a.set_xticklabels(["earlier", "later"])
        a.set_xlim(-0.3, 1.3)
        a.set_title(_lab(m), fontsize=11)
        a = axs[1, j]
        row = et.loc[m]
        a.axhspan(-row["margin"], row["margin"], color=BLUE, alpha=0.1)
        a.plot([0, 0], [row["ci_lo"], row["ci_hi"]], color="k", lw=1.5)
        a.plot(0, row["mean_change"], "o", color=RED if row["p_tost"] < 0.05 else "k")
        a.axhline(0, color="0.5", lw=0.8)
        a.axhline(row["mde"], color=ORANGE, ls=":", lw=1); a.axhline(-row["mde"], color=ORANGE, ls=":", lw=1)
        a.set_xticks([])
        a.set_title(f"p_t {row['p_t']:.2f}  p_W {row['p_wilcoxon']:.2f}\nTOST p {row['p_tost']:.3f}",
                    fontsize=9.5)
    axs[1, 0].set_ylabel("mean change later - earlier")
    h = axs[0, 0].get_legend_handles_labels()[0]
    fig.legend(handles=h + [plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=0.15, label="equivalence margin"),
                            Line2D([], [], color=ORANGE, ls=":", label="detectable change (80 % power)"),
                            Line2D([], [], ls="", marker="o", color=RED, label="equivalent (TOST p < 0.05)")],
               loc="outside lower center", ncol=len(h) + 3, frameon=False, fontsize=9)
    pl._save(fig, "stats_epoch_tests", modules=modules)
    plt.show()


def control_figure(modules="E", metrics=("dh_mean", "fit_h", "dpos_rms")):
    """Individuals (Shewhart) chart with 3-sigma limits from the moving range,
    and the EWMA with its limits, over the production order of the specimens
    (first scan of each)."""
    fig, axs = plt.subplots(len(metrics), 1, figsize=(10, 2.7 * len(metrics)), sharex=True,
                            constrained_layout=True)
    for a, m in zip(np.atleast_1d(axs), metrics):
        cc = st.control_chart(modules, m)
        x = np.arange(len(cc))
        at = cc.attrs
        a.plot(x, cc["x"], "o-", color="k", ms=5, lw=0.8, label="individual")
        a.plot(x, cc["ewma"], "-", color=BLUE, lw=1.6, label=f"EWMA, lambda = {at['lam']}")
        a.fill_between(x, cc["ewma_lo"], cc["ewma_hi"], color=BLUE, alpha=0.08)
        for v, ls in ((at["centre"], "-"), (at["ucl"], "--"), (at["lcl"], "--")):
            a.axhline(v, color=RED if ls == "--" else "0.5", ls=ls, lw=0.9)
        out = cc["out_I"].to_numpy()
        a.plot(x[out], cc["x"].to_numpy()[out], "o", color=RED, ms=9, mfc="none")
        a.set_ylabel(_lab(m), fontsize=10)
        a.set_title(f"centre {at['centre']:+.2f}, sigma {at['sigma']:.2f} (moving range / 1.128)",
                    fontsize=10, loc="left")
    a.set_xticks(x); a.set_xticklabels(cc["label"], rotation=0)
    a.set_xlabel("production order (first scan of each specimen)")
    np.atleast_1d(axs)[0].legend(fontsize=9, frameon=False, ncol=2, loc="upper left")
    pl._save(fig, "stats_control_chart", modules=modules)
    plt.show()


def persistence_figure(modules="E", key="dh"):
    """Left: out-of-sample RMSE of four forecasts of each specimen's later field.
    Middle: information coefficient of each specimen against the null of two
    different specimens. Right: the two anomaly fields of the specimen with the
    highest IC, earlier and later, on one scale."""
    pe = st.persistence(modules, key)
    P = st.panel(modules, key)
    models = ["design", "peers", "own", "shrunk"]
    names = {"design": r"design ($\boldsymbol{y}=0$)", "peers": r"peers $\boldsymbol{\mu}_{-i}$",
             "own": r"own earlier $\boldsymbol{y}_A$", "shrunk": r"$\boldsymbol{\mu}_{-i}+\rho(\boldsymbol{y}_A-\boldsymbol{\mu}_{-i})$"}
    fig = plt.figure(figsize=(17, 5.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.3, 1, 0.9, 0.9], wspace=0.3, left=0.05, right=0.97,
                          bottom=0.2, top=0.88)
    a = fig.add_subplot(gs[0])
    specs = list(dict.fromkeys(pe["specimen"]))
    w = 0.8 / len(models)
    for k, mdl in enumerate(models):
        d = pe[pe["model"] == mdl].set_index("specimen").loc[specs]
        a.bar(np.arange(len(specs)) + (k - 1.5) * w, d["rmse"], width=w,
              color=[GREY, "k", BLUE, RED][k], label=names[mdl])
    a.set_xticks(range(len(specs))); a.set_xticklabels(specs)
    a.set_ylabel("RMSE of the later field (mm)")
    r2 = pe.groupby("model")["r2_oos"].mean()
    a.set_title(f"out of sample, R$^2$ vs peers: own {r2['own']:+.2f}, shrunk {r2['shrunk']:+.2f}",
                fontsize=11)
    a.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    a = fig.add_subplot(gs[1])
    a.hist(pe.attrs["ic_null"], bins=15, color=GREY, label="different specimens")
    for i, (s, v) in enumerate(pe.attrs["ic"].items()):
        a.axvline(v, color=RED, lw=1.5)
        a.annotate(s, (v, a.get_ylim()[1] * (0.9 - 0.08 * i)), fontsize=8, color=RED, ha="right")
    p_emp = np.mean([np.mean(pe.attrs["ic_null"] >= v) for v in pe.attrs["ic"].values()])
    a.set_xlabel("IC"); a.set_title(f"same specimen (red) vs null; mean P(null >= IC) = {p_emp:.3f}",
                                    fontsize=10.5)
    best = max(pe.attrs["ic"], key=pe.attrs["ic"].get)
    pos = {s: k for k, s in enumerate(P["scans"])}
    A, B = next((a_, b_) for a_, b_ in sp.epoch_pairs(P["scans"]) if sp.SCAN_REGISTRY[a_]["specimen"] == best)
    spec = np.array([sp.SCAN_REGISTRY[s]["specimen"] for s in P["scans"]])
    mu = np.mean([P["X"][spec == s].mean(0) for s in np.unique(spec) if s != best], axis=0)
    u, v = P["X"][pos[A]] - mu, P["X"][pos[B]] - mu
    nrm = _sym_norm(np.concatenate([u, v]))
    for g, (vals, t) in zip((gs[2], gs[3]), ((u, f"{sp.label(A)} minus peers"), (v, f"{sp.label(B)} minus peers"))):
        a = fig.add_subplot(g)
        m = _gridmap(a, vals, P["keep"], nrm)
        a.set_title(t, fontsize=11)
    fig.colorbar(m, ax=a, shrink=0.8, label=r"$\Delta h-\mu_{-i}$ (mm)")
    pl._save(fig, "stats_persistence", modules=modules)
    plt.show()


def correlation_figure(modules=None):
    """Method-1 parameters: formal correlation implied by one fit (mean over the
    scans) and the cross-sectional Spearman correlation of the fitted values;
    right, the Spearman correlation of the scan-level numbers."""
    formal, cross = st.parameter_correlation(modules)
    mc = st.metric_correlation(modules)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    for a, (M, t, labs) in zip(axs, ((formal, "formal (one fit, mean over scans)", None),
                                     (cross, "cross-sectional (over the scans, Spearman)", None),
                                     (mc, "scan-level numbers (Spearman)", None))):
        im = a.imshow(M.to_numpy(float), cmap="coolwarm", vmin=-1, vmax=1)
        ticks = [f"${PSYM[p]}$" if p in PSYM else LABELS.get(p, p) for p in M.index]
        a.set_xticks(range(len(M))); a.set_xticklabels(ticks, rotation=45, ha="right", fontsize=9)
        a.set_yticks(range(len(M))); a.set_yticklabels(ticks, fontsize=9)
        for i in range(len(M)):
            for j in range(len(M)):
                a.text(j, i, f"{M.iat[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                       color="w" if abs(M.iat[i, j]) > 0.6 else "k")
        a.set_title(t, fontsize=11)
    fig.colorbar(im, ax=axs, shrink=0.8, label="correlation")
    pl._save(fig, "stats_correlation", modules=modules)
    plt.show()


def dz_figure(modules=None):
    """The tolerance dz in the scans. Left: the thickness step on the dz facets
    (median dh over III, VI, VII minus over the other facets), per scan, against
    the plain design (hollow) and the cast module (filled); the formwork's -dz
    and 0 dashed. Middle: median dh per facet against the cast module, one line
    per scan. Right: the same step of the positioning d_pos."""
    mods = sp.resolve(modules)
    t = st.dz_table(mods)
    dz = max(sp.dz_facets().values())
    fig, axs = plt.subplots(1, 3, figsize=(17, 0.28 * len(mods) + 3), constrained_layout=True,
                            gridspec_kw=dict(width_ratios=[1, 1.3, 1]))
    yy = np.arange(len(mods))[::-1]
    for a, key, title in ((axs[0], "dh_step", r"step of $\Delta h$ on the dz facets (mm)"),
                          (axs[2], "dpos_step", r"step of $d_{\mathrm{pos}}$ on the dz facets (mm)")):
        for y, n in zip(yy, mods):
            c, mk = STYLE.get(t.loc[n, "group"], ("0.4", "o"))
            a.plot([t.loc[n, f"{key}_plain"], t.loc[n, f"{key}_cast"]], [y, y], color=c, lw=0.8)
            a.plot(t.loc[n, f"{key}_plain"], y, marker=mk, color=c, mfc="none", ms=6)
            a.plot(t.loc[n, f"{key}_cast"], y, marker=mk, color=c, ms=6)
        a.axvline(0, color="k", lw=0.8, ls="--")
        if key == "dh_step":
            a.axvline(-dz, color=RED, lw=0.8, ls="--")
            a.annotate(f"formwork: -{dz:g}", (-dz, yy[0] + 0.6), color=RED, fontsize=9, ha="center")
        a.set_yticks(yy); a.set_yticklabels([sp.label(n) for n in mods], fontsize=8.5)
        a.set_xlabel(title)
    a = axs[1]
    facets = [f for f in ("I", "II", "III", "IV", "V", "VI", "VII") if f"dh_cast_{f}" in t]
    for n in mods:
        c, _ = STYLE.get(t.loc[n, "group"], ("0.4", "o"))
        a.plot(range(len(facets)), [t.loc[n, f"dh_cast_{f}"] for f in facets], color=c, lw=0.8, alpha=0.7)
    for k, f in enumerate(facets):
        if f in sp.dz_facets():
            a.axvspan(k - 0.4, k + 0.4, color=ORANGE, alpha=0.12)
    a.axhline(0, color="k", lw=0.8)
    a.set_xticks(range(len(facets))); a.set_xticklabels(facets)
    a.set_ylabel(r"median $h_{\mathrm{scan}}-h_{\mathrm{cast}}$ (mm)")
    a.set_title("per facet against the cast module, dz facets shaded", fontsize=11)
    _legend_groups(fig, set(t["group"]), extra=[
        Line2D([], [], ls="", marker="o", mfc="none", color="0.3", label="against the plain design"),
        Line2D([], [], ls="", marker="o", color="0.3", label="against the cast module")])
    pl._save(fig, "dz_tolerance", modules=mods)
    plt.show()
