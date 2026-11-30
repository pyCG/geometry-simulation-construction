"""slab_size_pareto_figures - the figures of notebooks/slab_size_pareto.ipynb, each readable on its own (user, 2026-11-15: a senior report,
everything understandable from the graphs). Every title states what the panel shows, every number is read from the results of slab_size_pareto.

    concept(res, path)   what is compared: the floor, the module section, the modules along the span and M_Ed against M_Rd
    method(res, path)    how: admissible designs, Pareto front, uniform pair of every front design
    fronts(res, path)    the tailored and the uniform Pareto front of every floor
    compare(res, path)   tailored against uniform and RC: carbon, cost, mass, utilisation, load capacity, deflection
    space3d(res, path)   load capacity, embodied carbon and material cost of every front design and its uniform pair (plotly)
    floor(res, path)     material cost and mass of the whole floor per slab type, and the differences
    summary(res, path)   the changes over the front of every floor and the utilisation
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import slab_size_pareto as szp  # noqa: E402
import slab_size_study as st  # noqa: E402

BLUE, ORANGE, GREY, RED, LIGHT = "#2a78d6", "#eb6834", "#6f6f6a", "#d03b3b", "#d9d9d4"
Q = 3.5                                   # the applied load of every floor [kN/m2]


# ---------------------------------------------------------------- values the figures read

def etas(d, L):
    """eta_i = M_Ed,i / M_Rd,i of every module, as slab_size_pareto.utilisation."""
    import slab_capacity as sc
    pos = sc.module_positions(int(d["n_y"]), float(L))
    M = [float(v) for v in str(d["M_mods"]).split(";")]
    mo = sc.m_own(sc.GAMMA_C * d["t_eq"] * 1e3, float(L))
    Lm, out = L / 1000.0, []
    for (yi, _, li), m in zip(pos, M):
        a, b = sc.module_stretch(yi, li, float(L))
        x = min(max(Lm / 2.0, a / 1000.0), b / 1000.0)
        out.append(1.5 * Q * x * (Lm - x) / 2.0 / (m - mo))
    return out


def m_rd(d, L):
    """M_Rd,i = M_R,i - 1.35 g L^2/8 of every module [kN m/m] and the stretches (y0, y1) [m]."""
    import slab_capacity as sc
    mo = sc.m_own(sc.GAMMA_C * d["t_eq"] * 1e3, float(L))
    st_ = [sc.module_stretch(y, l, float(L)) for y, _, l in sc.module_positions(int(d["n_y"]), float(L))]
    return [float(v) - mo for v in str(d["M_mods"]).split(";")], [(a / 1000.0, b / 1000.0) for a, b in st_]


def q_rd(d, L):
    """The applied load the floor carries [kN/m2]: q times the least reserve of its modules."""
    return Q / max(etas(d, L))


def rc(L):
    """The RC slab of least carbon of the span (slab_size_study): carbon, cost, mass and the applied load it carries."""
    r = st.load()[(L, "tailored")]["rc"]
    m_q = 1.5 * Q * (L / 1000.0)**2 / 8.0
    m_g = r["m_Ed"] - m_q
    return dict(gwp=r["gwp"], cost=r["cost"], mass=r["h"] * 2.5 + r["steel"], q_rd=Q * (r["m_Rd"] - m_g) / m_q, h=r["h"])


def sketch(L):
    with open(os.path.join(szp.floor_dir(L), "sketch.json")) as fh:
        return json.load(fh)


def _style():
    import fig_style
    fig_style.setup()
    return fig_style.INK


def _title(ax, text, ink):
    ax.set_title(text, fontsize=7.6, loc="left", color=ink)


def _save(fig, path):
    if path:
        for ext in ("pdf", "png"):
            fig.savefig(f"{path}.{ext}", bbox_inches="tight", dpi=250)


def _pct(a, b):
    return 100.0 * (a / b - 1.0)


# ---------------------------------------------------------------- 1, what is compared

def concept(res, path=None, L=6000):
    """(a) plan of the floor with its units and the modules along the span, (b) the mid-span module to scale, (c) the reinforcement of every
    module, tailored and uniform, coloured by its utilisation, (d) the design moment against the design resistance, on the tension side."""
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    ink = _style()
    T, U = res[L]["pairs"][0]
    sk = sketch(L)
    Lm, n_x, n_y = L / 1000.0, int(T["n_x"]), int(T["n_y"])
    Mt, stretch = m_rd(T, L)
    Mu, _ = m_rd(U, L)
    et, eu = etas(T, L), etas(U, L)
    nt = [int(v) for v in T["n_mods"].split(";")]
    nu = [int(v) for v in U["n_mods"].split(";")]
    s_t = [float(v) for v in T["s_mods"].split(";")]
    s_u = [float(v) for v in U["s_mods"].split(";")]
    cmap, norm = cm.Blues, colors.Normalize(0.3, 1.0)

    fig = plt.figure(figsize=(7.1, 6.3))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 0.95, 1.0], width_ratios=[1.0, 2.25], hspace=0.3, wspace=0.12)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, :])
    d = fig.add_subplot(gs[2, :], sharex=c)

    # (a) plan, the span y horizontal
    a.add_patch(plt.Rectangle((0, 0), Lm, Lm, fc="#f4f4f2", ec=ink, lw=0.8))
    for j in range(1, n_y):
        a.plot([j * Lm / n_y] * 2, [0, Lm], color=GREY, lw=0.7)
    for i in range(1, n_x):
        a.plot([0, Lm], [i * Lm / n_x] * 2, color=GREY, lw=0.7)
    a.add_patch(plt.Rectangle((0, 0), Lm / n_y, Lm / n_x, fc="#c9c9c4", ec=ink, lw=0.6))
    for y0, y1 in stretch[1:]:
        a.plot([y0] * 2, [0, Lm], color=BLUE, lw=0.6, ls=(0, (3, 2)))
    for k, (y0, y1) in enumerate(stretch):
        a.text((y0 + y1) / 2, Lm + 0.18, rf"${k}$", ha="center", va="bottom", fontsize=6.2, color=BLUE)
    for y in (0.0, Lm):
        a.plot([y, y], [-0.1, Lm + 0.1], color=ink, lw=2.6, solid_capstyle="butt")
    a.annotate("", xy=(Lm, -0.45), xytext=(0, -0.45), arrowprops=dict(arrowstyle="<|-|>", lw=0.6, color=ink, mutation_scale=6))
    a.text(Lm / 2, -0.55, rf"span $L_y = {Lm:.1f}$ m", ha="center", va="top", fontsize=6.6)
    a.text(-0.12, Lm / 2, "wall", rotation=90, ha="right", va="center", fontsize=6.2)
    a.text(Lm + 0.12, Lm / 2, "wall", rotation=90, ha="left", va="center", fontsize=6.2)
    a.text(Lm / (2 * n_y), Lm / (2 * n_x), "unit", ha="center", va="center", fontsize=5.8)
    a.set_xlim(-0.5, Lm + 0.5)
    a.set_ylim(-1.15, Lm + 0.55)
    a.set_aspect("equal")
    a.axis("off")
    _title(a, rf"(a) Floor: ${n_x}\times{n_y}$ units, modules $i = 0\dots{2 * n_y}$", ink)

    # (b) the mid-span module, to scale
    for p in sk["polys"]:
        x, z = np.asarray(p).T
        b.fill(x, z, fc=LIGHT, ec=ink, lw=0.6)
    xr, zr, kind = np.asarray(sk["x_r"]), np.asarray(sk["z_r"]), np.asarray(sk["kind"])
    labs = ("bottom flange, grid $s_{F,i}$", "webs, top flange", "extra layers $n_{E,i}$")
    for k, col in ((1, GREY), (0, BLUE), (2, RED)):
        b.scatter(xr[kind == k], zr[kind == k], s=2.2, color=col, lw=0, zorder=3, label=labs[k])
    allp = np.vstack([np.asarray(p) for p in sk["polys"]])
    x0, x1, z0, z1 = allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max()
    b.annotate("", xy=(x1, z0 - 45), xytext=(x0, z0 - 45), arrowprops=dict(arrowstyle="<|-|>", lw=0.6, color=ink, mutation_scale=6))
    b.text((x0 + x1) / 2, z0 - 55, rf"one unit wide, ${(x1 - x0):.0f}$ mm", ha="center", va="top", fontsize=6.4)
    b.annotate("", xy=(x1 + 40, z1), xytext=(x1 + 40, z0), arrowprops=dict(arrowstyle="<|-|>", lw=0.6, color=ink, mutation_scale=6))
    b.text(x1 + 55, (z0 + z1) / 2, rf"${z1 - z0:.0f}$ mm", ha="left", va="center", fontsize=6.4)
    b.set_aspect("equal")
    b.set_xlim(x0 - 20, x1 + 190)
    b.set_ylim(z0 - 175, z1 + 25)
    b.axis("off")
    b.legend(fontsize=6.0, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3, markerscale=2.5, handletextpad=0.1, columnspacing=1.0,
             title="textile layers (one dot per roving)", title_fontsize=6.0)
    _title(b, rf"(b) Section of the module at mid-span, to scale (least-carbon front design, {Lm:.1f} m)", ink)

    # (c) the modules along the span, tailored and uniform: fill = utilisation, vertical lines = grid s_F, red bars = extra layers
    rows = (("tailored", 1.25, s_t, nt, et), ("uniform", 0.0, s_u, nu, eu))
    for name, y, s, n, e in rows:
        for (y0, y1), si, ni, ei in zip(stretch, s, n, e):
            g = 0.012                                                # a small gap between the modules
            on = "white" if ei > 0.7 else ink
            c.add_patch(plt.Rectangle((y0 + g, y), y1 - y0 - 2 * g, 1.0, fc=cmap(norm(ei)), ec=ink, lw=0.5))
            for xx in np.arange(y0 + g + si * 0.006, y1 - g, si * 0.012):           # lines 12 m apart per m of grid: denser grid, denser lines
                c.plot([xx, xx], [y + 0.62, y + 0.94], color=on, lw=0.35, alpha=0.8)
            for k in range(ni):
                c.add_patch(plt.Rectangle((y0 + 0.05, y + 0.06 + k * 0.1), y1 - y0 - 0.1, 0.07, fc=RED, ec="none"))
            c.text((y0 + y1) / 2, y + 0.40, rf"${ei:.2f}$", ha="center", va="center", fontsize=6.0, color=on)
        c.text(-0.08, y + 0.5, name, ha="right", va="center", fontsize=6.8, color=BLUE if name == "tailored" else ORANGE)
    c.set_xlim(-0.75, Lm + 0.05)
    c.set_ylim(-0.1, 2.35)
    c.axis("off")
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = c.inset_axes([1.01, 0.1, 0.012, 0.8])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$\eta_i = M_{\mathrm{Ed},i}/M_{\mathrm{Rd},i}$", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.6)
    c.text(Lm / 2, 2.27, r"number and colour: utilisation $\eta_i$ \quad lines: textile grid $s_{F,i}$, denser = more fibre \quad red bars: extra layers $n_{E,i}$",
           ha="center", va="bottom", fontsize=6.0, color=GREY)
    _title(c, rf"(c) Tailored: each module only as strong as its moment. Uniform: every module as the one at mid-span, $\bar\eta$ {T['eta']:.2f} $\to$ {U['eta']:.2f}", ink)

    # (d) moments on the tension side
    y = np.linspace(0, Lm, 300)
    med = 1.5 * Q * y * (Lm - y) / 2.0
    d.fill_between(y, 0, med, color=LIGHT, lw=0)
    d.plot(y, med, color=ink, lw=1.0)
    for M, col, ls in ((Mt, BLUE, "-"), (Mu, ORANGE, (0, (3, 1.5)))):
        xs = np.ravel([[a_, b_] for a_, b_ in stretch])
        d.plot(xs, np.repeat(M, 2), color=col, lw=1.3, ls=ls)
    k = len(stretch) // 2
    d.text(Lm / 2, max(med) * 0.5, r"design moment $M_{\mathrm{Ed}}(y)$ of $1.5\,q$", fontsize=6.6, ha="center", va="center")
    d.annotate("tailored $M_{\\mathrm{Rd},i}$:\nsteps follow $M_{\\mathrm{Ed}}$", xy=((stretch[1][0] + stretch[1][1]) / 2, Mt[1]), xytext=(0.9, max(Mu) * 1.42),
               fontsize=6.0, color=BLUE, ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=BLUE))
    d.annotate("uniform $M_{\\mathrm{Rd}}$: the mid-span\nresistance everywhere", xy=((stretch[-1][0] + stretch[-1][1]) / 2, Mu[-1]), xytext=(Lm - 0.9, max(Mu) * 1.42),
               fontsize=6.0, color=ORANGE, ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=ORANGE))
    d.invert_yaxis()
    d.set_ylim(max(Mu) * 1.65, -1.0)
    d.set_ylabel(r"$M$ [kNm/m], tension side")
    d.spines["bottom"].set_position(("data", 0.0))
    d.xaxis.set_ticks_position("top")
    d.tick_params(axis="x", pad=1)
    d.text(1.0, 1.0, r"$y$ [m]", transform=d.transAxes, fontsize=6.6, ha="left", va="bottom")
    _title(d, rf"(d) Moment along the span, $q = {Q}$ kN/m$^2$: the gap between a step and $M_{{\mathrm{{Ed}}}}$ is unused material", ink)
    d.title.set_position((0.0, 1.1))
    _save(fig, path)
    return fig


# ---------------------------------------------------------------- 2, how the comparison is made

def method(res, path=None, floors=(3000, 6000)):
    import matplotlib.pyplot as plt
    ink = _style()
    fig, axs = plt.subplots(1, len(floors), figsize=(7.1, 2.7))
    fig.subplots_adjust(wspace=0.22)
    for ax, L in zip(axs, floors):
        sk, P = sketch(L), res[L]["pairs"]
        cl = np.asarray(sk["cloud"])
        ax.scatter(cl[:, 2], cl[:, 0], s=1.2, color=LIGHT, lw=0)
        wt, gt = [T["w_qp"] for T, _ in P], [T["gwp"] for T, _ in P]
        for T, U in P:
            ax.annotate("", xy=(U["w_qp"], U["gwp"]), xytext=(T["w_qp"], T["gwp"]), arrowprops=dict(arrowstyle="-|>", lw=0.35, color=ORANGE, mutation_scale=4, shrinkA=0, shrinkB=0))
        ax.plot(wt, gt, color=BLUE, lw=1.1, marker="o", ms=1.6, zorder=4)
        ax.scatter([U["w_qp"] for _, U in P], [U["gwp"] for _, U in P], s=5, facecolors="none", edgecolors=ORANGE, lw=0.5, zorder=5)
        lim = L / 250.0
        ax.axvline(lim, color=GREY, lw=0.6, ls=(0, (4, 2)))
        ax.text(lim, 1.0, rf" $L/250 = {lim:.0f}$ mm", transform=ax.get_xaxis_transform(), fontsize=6.0, color=GREY, va="top", ha="left")
        gu = [U["gwp"] for _, U in P]
        ax.set_ylim(min(gt) - 0.6, min(max(gu) + 1.0, np.percentile(cl[:, 0], 90)))
        ax.set_xlim(0, max(wt) * 1.6)
        box = dict(fc="white", ec="none", alpha=0.85, pad=1.0)
        cin = cl[(cl[:, 2] < max(wt) * 1.5) & (cl[:, 0] > min(gt) + 1.0) & (cl[:, 0] < ax.get_ylim()[1] - 0.5)]
        xr_, yr_ = ax.get_xlim(), ax.get_ylim()
        aim = np.array([xr_[0] + 0.62 * (xr_[1] - xr_[0]), yr_[0] + 0.72 * (yr_[1] - yr_[0])])
        c0 = cin[np.argmin(((cin[:, 2] - aim[0]) / (xr_[1] - xr_[0]))**2 + ((cin[:, 0] - aim[1]) / (yr_[1] - yr_[0]))**2)] if len(cin) else cl[0]
        ax.annotate(rf"\textbf{{1}} {len(cl):,} admissible designs:".replace(",", r"\,") + "\nevery module carries $M_{\mathrm{Ed},i}$", xy=(c0[2], c0[0]),
                    xytext=(0.70, 0.86), textcoords="axes fraction", fontsize=6.2, color=GREY, ha="center", va="center", bbox=box, zorder=7,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
        T0 = P[len(P) // 2][0]
        ax.annotate(rf"\textbf{{2}} Pareto front, {len(P)} designs:" + "\nno other design has less\ncarbon and less deflection", xy=(T0["w_qp"], T0["gwp"]),
                    xytext=(0.80, 0.30), textcoords="axes fraction", fontsize=6.2, color=BLUE, ha="center", va="center", bbox=box, zorder=7,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=BLUE))
        k1 = int(np.argmax([_pct(U["gwp"], T["gwp"]) for T, U in P]))
        T1, U1 = P[k1]
        ax.annotate(rf"\textbf{{3}} each front design again with" + "\none reinforcement in every module:\n" + rf"up to ${_pct(U1['gwp'], T1['gwp']):+.1f}$\,\% CO$_2$",
                    xy=(U1["w_qp"], U1["gwp"]), xytext=(0.48 if L == floors[0] else 0.25, 0.62), textcoords="axes fraction", fontsize=6.2, color=ORANGE, ha="center", va="center", bbox=box, zorder=7,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=ORANGE))
        ax.set_xlabel(r"deflection $w_{qp}$ [mm] $\leftarrow$ stiffer")
        ax.set_ylabel(r"embodied carbon [kg\,CO$_2$-eq/m$^2$]")
        _title(ax, rf"Floor ${L / 1000:.1f}\times{L / 1000:.1f}$ m", ink)
    fig.suptitle(r"Method: the comparison runs over every design on the Pareto front, each paired with itself in uniform reinforcement", fontsize=7.8, x=0.07, ha="left", y=1.02)
    _save(fig, path)
    return fig


# ---------------------------------------------------------------- 3, the two Pareto fronts of every floor

def _nondominated(pts):
    """The points (w, g) that no other point beats in both, sorted by w."""
    pts = sorted(pts)
    out, best = [], np.inf
    for w, g in pts:
        if g < best - 1e-12:
            out.append((w, g))
            best = g
    return np.array(out)


def fronts(res, path=None):
    """Per floor the Pareto front of the tailored designs and the front of the same designs with one reinforcement in every module, all
    floors in one row on shared axes (user, 2026-11-15): embodied carbon against the deflection over L_y/250, over the admissible designs."""
    import matplotlib.pyplot as plt
    ink = _style()
    Ls = sorted(res)
    fig, axs = plt.subplots(1, len(Ls), figsize=(7.1, 2.35), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.07, top=0.74, bottom=0.2)
    G, X = [], []
    for ax, L in zip(axs, Ls):
        P, cl = res[L]["pairs"], np.asarray(sketch(L)["cloud"])
        lim = L / 250.0
        T = _nondominated([(t["w_qp"] / lim, t["gwp"]) for t, _ in P])
        U = _nondominated([(u["w_qp"] / lim, u["gwp"]) for _, u in P])
        ax.scatter(cl[:, 2] / lim, cl[:, 0], s=0.5, color=LIGHT, lw=0)
        ax.plot(T[:, 0], T[:, 1], color=BLUE, lw=1.0, marker="o", ms=1.4, zorder=4)
        ax.plot(U[:, 0], U[:, 1], color=ORANGE, lw=1.0, marker="D", ms=1.3, zorder=4)
        ax.axvline(1.0, color=GREY, lw=0.6, ls=(0, (4, 2)))
        G += list(T[:, 1]) + list(U[:, 1])
        X += list(T[:, 0]) + list(U[:, 0])
        med = float(np.median([_pct(u["gwp"], t["gwp"]) for t, u in P]))
        ax.set_title(rf"\textbf{{{L / 1000:.1f} m}}" + "\n" + rf"${med:+.1f}$\,\%", fontsize=7.2, loc="left", color=ink)
        ax.tick_params(labelsize=6.2)
        ax.set_xlabel(r"$w_{qp}/(L_y/250)$", fontsize=6.6)
    axs[0].set_ylim(min(G) - 0.06 * np.ptp(G), max(G) + 0.08 * np.ptp(G))
    axs[0].set_xlim(0, max(X) * 1.08)
    axs[0].set_ylabel(r"CO$_2$ [kg/m$^2$]", fontsize=6.8)
    axs[0].text(1.0, 0.02, r" $L_y/250$", transform=axs[0].get_xaxis_transform(), fontsize=5.8, color=GREY, va="bottom")
    h = [plt.Line2D([], [], color=BLUE, lw=1.0, marker="o", ms=2.5), plt.Line2D([], [], color=ORANGE, lw=1.0, marker="D", ms=2.5),
         plt.Line2D([], [], ls="none", marker="o", ms=2.5, color=LIGHT)]
    fig.legend(h, ["tailored front", "uniform front, same geometries", "admissible designs"], loc="upper center", ncol=3, fontsize=6.6,
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    _save(fig, path)
    return fig


# ---------------------------------------------------------------- 4, tailored against uniform, value by value

def rc_eta(L):
    """Mean utilisation of the RC slab over the span: one section, M_Ed a parabola, so 2/3 of the utilisation at mid-span."""
    r = st.load()[(L, "tailored")]["rc"]
    m_q = 1.5 * Q * (L / 1000.0)**2 / 8.0
    return 2.0 / 3.0 * m_q / (r["m_Rd"] - (r["m_Ed"] - m_q))


def compare(res, path=None):
    """Tailored against uniform on every floor, all front designs: (a) embodied carbon, (b) material cost, (c) mass, (d) mean utilisation,
    (e) load capacity q_Rd, (f) deflection; the RC slab of the span as reference."""
    import matplotlib.pyplot as plt
    ink = _style()
    Ls = sorted(res)
    Lm = np.array(Ls) / 1000.0
    R = [rc(L) for L in Ls]
    vals = {"gwp": lambda d, L: d["gwp"], "cost": lambda d, L: d["cost"], "mass": lambda d, L: d["mass"], "eta": lambda d, L: d["eta"],
            "q": q_rd, "w": lambda d, L: d["w_qp"] / (L / 250.0)}
    rcv = {"gwp": [r["gwp"] for r in R], "cost": [r["cost"] for r in R], "mass": [r["mass"] for r in R], "eta": [rc_eta(L) for L in Ls],
           "q": [r["q_rd"] for r in R], "w": None}
    med = lambda k, j, L: float(np.median([vals[k](p[j], L) for p in res[L]["pairs"]]))  # noqa: E731
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.7))
    fig.subplots_adjust(wspace=0.36, hspace=0.62, top=0.84)
    gT = [med("gwp", 0, L) / r["gwp"] for L, r in zip(Ls, R)]
    cT = [med("cost", 0, L) / r["cost"] for L, r in zip(Ls, R)]
    mT = [r["mass"] / med("mass", 0, L) for L, r in zip(Ls, R)]
    eT, eU = [med("eta", 0, L) for L in Ls], [med("eta", 1, L) for L in Ls]
    qT = [vals["q"](p[j], L) for L in Ls for p in res[L]["pairs"] for j in (0, 1)]
    wU = [float(np.median([u["w_qp"] / t["w_qp"] for t, u in res[L]["pairs"]])) for L in Ls]
    qR = [r["q_rd"] / Q for r in R]
    spec = (("gwp", r"embodied carbon [kg\,CO$_2$-eq/m$^2$]", rf"(a) Carbon: waterbomb" + "\n" + rf"{100 * min(gT):.0f} to {100 * max(gT):.0f}\,\% of the RC slab", False),
            ("cost", r"material cost [EUR/m$^2$]", rf"(b) Cost: RC slab" + "\n" + rf"{100 * (1 - 1 / min(cT)):.0f} to {100 * (1 - 1 / max(cT)):.0f}\,\% cheaper", False),
            ("mass", r"mass [kg/m$^2$]", rf"(c) Mass: RC slab" + "\n" + rf"{min(mT):.0f} to {max(mT):.0f} times heavier", True),
            ("eta", r"mean utilisation $\bar\eta$", rf"(d) Utilisation: tailored {min(eT):.2f}--{max(eT):.2f}," + "\n" + rf"uniform {min(eU):.2f}--{max(eU):.2f}, RC slab less", False),
            ("q", r"load capacity $q_{\mathrm{Rd}}$ [kN/m$^2$]", rf"(e) Load capacity: both waterbombs" + "\n" + rf"carry $q$, RC slab {min(qR):.2f} to {max(qR):.1f} times", False),
            ("w", r"deflection $w_{qp}/(L_y/250)$", rf"(f) Deflection: uniform {100 * (1 - max(wU)):.0f} to {100 * (1 - min(wU)):.0f}\,\%" + "\n" + r"stiffer, no change in kind", False))
    for ax, (k, ylab, title, log) in zip(axs.ravel(), spec):
        szp._box(ax, Lm, [[vals[k](T, L) for T, _ in res[L]["pairs"]] for L in Ls], BLUE, dx=-0.11, hw=0.09)
        szp._box(ax, Lm, [[vals[k](U, L) for _, U in res[L]["pairs"]] for L in Ls], ORANGE, dx=0.11, hw=0.09)
        if rcv[k] is not None:
            ax.plot(Lm, rcv[k], color=GREY, lw=1.0, marker="s", ms=2.4, zorder=3)
        if log:
            from matplotlib.ticker import ScalarFormatter, NullFormatter
            ax.set_yscale("log")
            ax.set_yticks([50, 100, 200, 400, 600])
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
        if k == "q":
            ax.axhline(Q, color=RED, lw=0.6, ls=(0, (4, 2)))
            dfl = [j for j, L in enumerate(Ls) if rc_governs(L)[0] == "deflection"]
            ax.scatter(Lm[dfl], np.array(rcv[k])[dfl], s=9, marker="s", facecolors="white", edgecolors=GREY, lw=0.9, zorder=4)
            ax.text(Lm[0] + 0.15, rcv[k][0], r"open: steel set by $L/250$", fontsize=5.4, color=GREY, va="center", ha="left")
            ax.set_ylim(2.6, None)
            ax.text(Lm[-1] + 0.3, Q - 0.12, r"applied $q = 3.5$", fontsize=5.6, color=RED, va="top", ha="right")
        if k == "w":
            ax.axhline(1.0, color=RED, lw=0.6, ls=(0, (4, 2)))
            ax.set_ylim(-0.9, None)
            ax.text(Lm[-1] + 0.3, -0.25, r"dashed: $L_y/250$, RC meets it", fontsize=5.6, color=RED, va="top", ha="right")
        if k == "eta":
            ax.set_ylim(0.0, 1.03)
            ax.axhline(1.0, color=GREY, lw=0.5)
        ax.set_ylabel(ylab, fontsize=6.6)
        ax.set_xticks(Lm)
        ax.set_xticklabels([f"{v:.1f}" for v in Lm], fontsize=5.8)
        ax.set_xlim(Lm[0] - 0.35, Lm[-1] + 0.35)
        ax.tick_params(labelsize=5.8)
        _title(ax, title, ink)
    for ax in axs[1]:
        ax.set_xlabel(r"floor $L_x = L_y$ [m]", fontsize=6.6)
    h = [plt.Line2D([], [], color=BLUE, lw=4, alpha=0.5), plt.Line2D([], [], color=ORANGE, lw=4, alpha=0.5),
         plt.Line2D([], [], color=GREY, lw=1.0, marker="s", ms=2.4)]
    fig.legend(h, ["waterbomb, tailored (Pareto front)", "waterbomb, uniform (same designs)", "RC slab, EC2"], fontsize=6.4, frameon=False,
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.07, 0.945, r"Boxes: median, quartiles and range over the Pareto front of each floor. One module type adds material where the moment is small; "
             "the load capacity stays the same.", fontsize=6.4, color=GREY, ha="left")
    _save(fig, path)
    return fig


# ---------------------------------------------------------------- 5, load capacity, carbon and cost in 3-D

def cap(d, L):
    """Load capacity of a waterbomb floor: the design moment resistance of its strongest module, at mid-span [kN m/m]."""
    return max(m_rd(d, L)[0])


def rc_cap(L):
    """The same for the RC slab: m_Rd less the own weight with 1.35 [kN m/m]."""
    r = st.load()[(L, "tailored")]["rc"]
    return r["m_Rd"] - (r["m_Ed"] - 1.5 * Q * (L / 1000.0)**2 / 8.0)


def rc_governs(L):
    """Which check sets the RC slab: 'deflection' when w_qp/(L/250) exceeds m_Ed/m_Rd, else 'bending'; and both ratios."""
    import slab_inputs
    import slab_rc_ec2
    r = st.load()[(L, "tailored")]["rc"]
    i = dict(slab_inputs.load(), L_y=float(L), L_x=float(L))
    out, _ = slab_rc_ec2.checks(i, r["h"], r["phi"], r["s"])
    b, w = out["bending"]["value"] / out["bending"]["limit"], out["deflection"]["value"] / out["deflection"]["limit"]
    return ("deflection" if w > b else "bending"), b, w


def m_ed(L):
    """The design moment of the applied load at mid-span, the load capacity every floor needs [kN m/m]."""
    return 1.5 * Q * (L / 1000.0)**2 / 8.0


def _space_points(res):
    Ls = sorted(res)
    out = {}
    for pick, key in ((0, "T"), (1, "U")):
        out[key] = [(L, cap(p[pick], L), p[pick]["gwp"], p[pick]["cost"], q_rd(p[pick], L), p[pick]["w_qp"]) for L in Ls for p in res[L]["pairs"]]
    out["R"] = [(L, rc_cap(L), rc(L)["gwp"], rc(L)["cost"], rc(L)["q_rd"], np.nan) for L in Ls]
    return out


def _space_title(res):
    Ls = sorted(res)
    med = [float(np.median([_pct(U[k], T[k]) for T, U in res[L]["pairs"]])) for L in Ls for k in ("gwp", "cost")]
    return (f"Load capacity, embodied carbon and material cost of the waterbomb floors 3.0 to 6.0 m: every design carries the design moment of its span and little more. "
            f"One module type (uniform) keeps the capacity and moves each design up in carbon and cost, by {min(med):.1f} to {max(med):.1f} % (median per floor).")


def space3d(res, path=None):
    """Every front design and its uniform pair of every floor in (load capacity, embodied carbon, material cost); plotly, turnable."""
    import plotly.graph_objects as go
    P, Ls = _space_points(res), sorted(res)
    traces = []
    for key, name, col, sym, size in (("T", "waterbomb, tailored (Pareto front)", BLUE, "circle", 3.2), ("U", "waterbomb, uniform (same geometry)", ORANGE, "diamond-open", 3.4)):
        L, x, y, z, q, w = map(list, zip(*P[key]))
        t = [f"floor {a / 1000:.1f} m<br>q_Rd {b:.2f} kN/m²<br>w_qp {c:.0f} mm" for a, b, c in zip(L, q, w)]
        traces.append(go.Scatter3d(x=x, y=y, z=z, mode="markers", name=name, text=t,
                                   hovertemplate="%{text}<br>M_Rd %{x:.1f} kNm/m<br>%{y:.1f} kg CO2-eq/m²<br>%{z:.1f} EUR/m²<extra></extra>",
                                   marker=dict(size=size, color=col, symbol=sym, line=dict(width=1, color=col))))
    for L in Ls:                                                     # the floor size next to its least-carbon tailored design
        T = res[L]["pairs"][0][0]
        traces.append(go.Scatter3d(x=[cap(T, L)], y=[T["gwp"]], z=[T["cost"]], mode="text", text=[f"{L / 1000:.1f} m"], textposition="middle left",
                                   textfont=dict(size=10, color=BLUE), showlegend=False, hoverinfo="skip"))
    fig = go.Figure(traces)
    fig.update_layout(width=900, height=680, margin=dict(l=0, r=0, t=90, b=0), font=dict(family="CMU Serif, Times New Roman, serif", size=12),
                      title=dict(text=_space_title(res).replace(": every", ":<br>every").replace(". One", ".<br>One"), font=dict(size=13), x=0.01),
                      legend=dict(x=0.01, y=0.84, bgcolor="rgba(255,255,255,0.7)"),
                      scene=dict(xaxis_title="load capacity M_Rd at mid-span [kNm/m]", yaxis_title="embodied carbon [kg CO2-eq/m²]", zaxis_title="material cost [EUR/m²]",
                                 camera=dict(eye=dict(x=1.6, y=-1.6, z=0.75)), aspectmode="cube"))
    if path:
        fig.write_html(f"{path}.html", include_plotlyjs="cdn")
    return fig


def space3d_static(res, path=None):
    """The 3-D view of space3d as a static figure for print, each point dropped to the floor of the box as a shadow."""
    import matplotlib.pyplot as plt
    ink = _style()
    P, Ls = _space_points(res), sorted(res)
    fig = plt.figure(figsize=(7.1, 4.8))
    ax = fig.add_subplot(projection="3d")
    z0 = 5.0 * np.floor(min(r[3] for r in P["T"]) / 5.0) - 5.0
    for key, col, mk, name in (("T", BLUE, "o", "waterbomb, tailored (Pareto front)"), ("U", ORANGE, "D", "waterbomb, uniform (same geometry)")):
        L, x, y, z, q, w = map(np.array, zip(*P[key]))
        ax.scatter(x, y, np.full_like(z, z0), s=3, color=col, alpha=0.35, lw=0, depthshade=False)
        ax.scatter(x, y, z, s=7 if key == "T" else 8, marker=mk, depthshade=False, label=name, lw=0.5,
                   facecolors=col if key == "T" else "none", edgecolors=col)
    for L in Ls:
        top = max((p[1] for p in res[L]["pairs"] if p[1]["cost"] < 80), key=lambda d: d["cost"])
        ax.text(cap(top, L), top["gwp"], top["cost"] + 5, rf"{L / 1000:.1f}\,m", fontsize=6.2, color=ink, ha="center",
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4))
    ax.set_zlim(z0, None)
    ax.set_xlabel(r"load capacity $M_{\mathrm{Rd}}$ at mid-span [kNm/m]", labelpad=2)
    ax.set_ylabel(r"embodied carbon [kg\,CO$_2$-eq/m$^2$]", labelpad=2)
    ax.set_zlabel(r"material cost [EUR/m$^2$]", labelpad=2)
    ax.view_init(elev=20, azim=-62)
    ax.tick_params(labelsize=6, pad=0)
    ax.legend(fontsize=6.2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.95))
    t = _space_title(res).replace("%", r"\%").replace("Load capacity, embodied carbon and material cost of the waterbomb floors 3.0 to 6.0 m: e", "E")
    ax.set_title(t.replace(". One", ".\nOne") + "\nNumbers: floor size. Shadows: projection on the carbon--capacity plane.", fontsize=7.4, loc="left", color=ink)
    _save(fig, path)
    return fig


# ---------------------------------------------------------------- 6, the whole floor: cost and mass per slab type

def floor(res, path=None):
    """(a) material cost and (b) mass of the whole floor L x L for the three slab types, median and range over the front, (c) the change
    against the tailored floor."""
    import matplotlib.pyplot as plt
    from matplotlib import colors
    ink = _style()
    Ls = sorted(res)
    Lm = np.array(Ls) / 1000.0
    area = Lm**2
    R = [rc(L) for L in Ls]

    def band(k, j, scale):
        v = [np.array([p[j][k] for p in res[L]["pairs"]]) * a for L, a in zip(Ls, scale)]
        return np.array([np.median(x) for x in v]), np.array([x.min() for x in v]), np.array([x.max() for x in v])

    fig = plt.figure(figsize=(7.1, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.72], wspace=0.28, hspace=0.5)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    for a, k, sc_, rk, lab, log in ((ax[0], "cost", 1e-3 * area, "cost", r"material cost of the floor [kEUR]", False),
                                    (ax[1], "mass", 1e-3 * area, "mass", r"mass of the floor [t]", True)):
        for j, col, name in ((0, BLUE, "waterbomb, tailored"), (1, ORANGE, "waterbomb, uniform")):
            m, lo, hi = band(k, j, sc_)
            a.fill_between(Lm, lo, hi, color=col, alpha=0.18, lw=0)
            a.plot(Lm, m, color=col, lw=1.2, marker="o", ms=2.2, label=name)
        a.plot(Lm, [r[rk] * s for r, s in zip(R, sc_)], color=GREY, lw=1.2, marker="s", ms=2.4, label="RC slab, EC2")
        a.set_ylabel(lab)
        a.set_xlabel(r"floor $L_x = L_y$ [m]")
        if log:
            a.set_yscale("log")
    mt, _, _ = band("mass", 0, 1e-3 * area)
    ct, _, _ = band("cost", 0, 1e-3 * area)
    mr = np.array([r["mass"] * s for r, s in zip(R, 1e-3 * area)])
    cr = np.array([r["cost"] * s for r, s in zip(R, 1e-3 * area)])
    dc = _pct(ct, cr)
    _title(ax[0], rf"(a) Material cost of the floor: the RC slab is the cheapest", ink)
    _title(ax[1], rf"(b) Mass of the floor: the RC slab is {(mr / mt).min():.0f} to {(mr / mt).max():.0f} times heavier", ink)
    ax[0].legend(fontsize=5.8, frameon=False, loc="upper left")
    ax[1].text(Lm[-1], mt[-1] * 0.62, "band: range over\nthe Pareto front", fontsize=5.6, color=GREY, ha="right", va="top")

    # (c) the change against the tailored floor, uniform paired, RC against the median of the tailored front
    rows = []
    for k, name in (("cost", "uniform, cost"), ("mass", "uniform, mass")):
        rows.append((name, [np.median([_pct(U[k], T[k]) for T, U in res[L]["pairs"]]) for L in Ls]))
    for k, name in (("cost", "RC, cost"), ("mass", "RC, mass")):
        rows.append((name, [_pct(r[k], np.median([T[k] for T, _ in res[L]["pairs"]])) for r, L in zip(R, Ls)]))
    V = np.array([v for _, v in rows])
    C = V / np.maximum(np.abs(V).max(axis=1, keepdims=True), 1e-9)          # each row on its own scale: red = more than tailored, blue = less
    ax[2].imshow(C, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            v = V[i, j]
            txt = rf"${v:+.1f}$" if abs(v) < 100 else rf"$\times{1 + v / 100:.0f}$"
            ax[2].text(j, i, txt + (r"\,\%" if abs(v) < 100 else ""), ha="center", va="center", fontsize=6.6, color="white" if abs(C[i, j]) > 0.85 else ink)
    ax[2].set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=6.4)
    ax[2].set_xticks(range(len(Ls)), [f"{v:.1f}" for v in Lm], fontsize=6.2)
    ax[2].set_xlabel(r"floor $L_x = L_y$ [m]")
    ax[2].tick_params(length=0)
    for s in ax[2].spines.values():
        s.set_visible(False)
    ax[2].axhline(1.5, color="white", lw=2.0)
    _title(ax[2], r"(c) Change against the tailored waterbomb floor, median over the Pareto front: red = more, blue = less", ink)
    _save(fig, path)
    return fig


# ---------------------------------------------------------------- 7, the changes over the front

def summary(res, path=None):
    """(a) change of the embodied carbon along the front, (b) change of carbon and cost and (c) of the mass per floor, (d) mean utilisation."""
    import matplotlib.pyplot as plt
    from matplotlib import cm
    ink = _style()
    Ls = sorted(res)
    Lm = np.array(Ls) / 1000.0
    cols = {L: cm.viridis(0.08 + 0.84 * k / max(1, len(Ls) - 1)) for k, L in enumerate(Ls)}
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 4.6))
    fig.subplots_adjust(wspace=0.34, hspace=0.55)
    a, b, c, d = axs.ravel()
    for L in Ls:
        P = res[L]["pairs"]
        a.scatter([T["w_qp"] / (L / 250.0) for T, _ in P], [_pct(U["gwp"], T["gwp"]) for T, U in P], s=5, color=cols[L], lw=0, label=rf"{L / 1000:.1f} m")
    a.axvline(1.0, color=GREY, lw=0.6, ls=(0, (4, 2)))
    a.text(1.0, 1.0, r" $L/250$", transform=a.get_xaxis_transform(), fontsize=6.0, color=GREY, va="top")
    a.set_xlabel(r"deflection $w_{qp}/(L_y/250)$ $\rightarrow$ lighter, softer designs")
    a.set_ylabel(r"$\Delta$ CO$_2$, uniform vs tailored [\%]")
    a.legend(fontsize=5.6, frameon=False, ncol=2, loc="lower right", handletextpad=0.1, columnspacing=0.6)
    _title(a, r"(a) Softer, lower-carbon designs pay most", ink)
    med = lambda L, k: float(np.median([_pct(U[k], T[k]) for T, U in res[L]["pairs"]]))  # noqa: E731
    for k, col, dx in (("gwp", BLUE, -0.11), ("cost", "#a48fdb", 0.11)):
        szp._box(b, Lm, [[_pct(U[k], T[k]) for T, U in res[L]["pairs"]] for L in Ls], col, dx=dx, hw=0.09)
        b.plot([], [], color=col, lw=4, alpha=0.5, label="embodied carbon" if k == "gwp" else "material cost")
    b.legend(fontsize=5.8, frameon=False, loc="upper left")
    b.set_ylabel(r"uniform vs tailored [\%]")
    _title(b, rf"(b) Carbon $+{med(Ls[0], 'gwp'):.1f}$ to $+{med(Ls[-1], 'gwp'):.1f}$\,\%, cost similar (median)", ink)
    szp._box(c, Lm, [[_pct(U["mass"], T["mass"]) for T, U in res[L]["pairs"]] for L in Ls], GREY)
    first = next(L for L in Ls if med(L, "mass") > 0.5)
    c.axvspan(first / 1000.0 - 0.25, Lm[-1] + 0.35, color=RED, alpha=0.06, lw=0)
    c.text(first / 1000.0 - 0.2, 0.97, "extra layers needed:\nevery module gets the\nstrip thickening", transform=c.get_xaxis_transform(), fontsize=5.8, color=RED, va="top")
    c.set_ylabel(r"$\Delta$ mass [\%]")
    _title(c, rf"(c) Mass: median unchanged below {first / 1000:.1f} m", ink)
    szp._box(d, Lm, [[T["eta"] for T, _ in res[L]["pairs"]] for L in Ls], BLUE, dx=-0.11, hw=0.09)
    szp._box(d, Lm, [[U["eta"] for _, U in res[L]["pairs"]] for L in Ls], ORANGE, dx=0.11, hw=0.09)
    d.plot([], [], color=BLUE, lw=4, alpha=0.5, label="tailored")
    d.plot([], [], color=ORANGE, lw=4, alpha=0.5, label="uniform")
    d.legend(fontsize=5.8, frameon=False, loc="lower left")
    d.set_ylim(0.5, 1.02)
    d.set_ylabel(r"mean utilisation $\bar\eta$")
    eta = lambda L, j: float(np.median([p[j]["eta"] for p in res[L]["pairs"]]))  # noqa: E731
    _title(d, rf"(d) Tailored uses {eta(Ls[0], 0):.2f} to {eta(Ls[-1], 0):.2f} of the resistance, uniform {min(eta(L, 1) for L in Ls):.2f} to {max(eta(L, 1) for L in Ls):.2f}", ink)
    for x in (b, c, d):
        x.set_xlabel(r"floor $L_x = L_y$ [m]")
        x.set_xticks(Lm)
        x.set_xticklabels([f"{v:.1f}" for v in Lm])
        x.set_xlim(Lm[0] - 0.35, Lm[-1] + 0.35)
    for x in (b, c):
        x.axhline(0.0, color=GREY, lw=0.5)
    _save(fig, path)
    return fig



# ---------------------------------------------------------------- the key messages, every number from the results

def key_messages(res):
    Ls = sorted(res)
    a, z = Ls[0], Ls[-1]
    med = lambda L, k: float(np.median([_pct(U[k], T[k]) for T, U in res[L]["pairs"]]))  # noqa: E731
    eta = lambda L, j: float(np.median([p[j]["eta"] for p in res[L]["pairs"]]))  # noqa: E731
    spread = max(np.ptp([_pct(U["gwp"], T["gwp"]) for T, U in res[L]["pairs"]]) for L in Ls)
    R = {L: rc(L) for L in Ls}
    tg = {L: np.median([T["gwp"] for T, _ in res[L]["pairs"]]) for L in Ls}
    tc = {L: np.median([T["cost"] for T, _ in res[L]["pairs"]]) for L in Ls}
    tm = {L: np.median([T["mass"] for T, _ in res[L]["pairs"]]) for L in Ls}
    g = [100 * tg[L] / R[L]["gwp"] for L in Ls]
    c = [-_pct(R[L]["cost"], tc[L]) for L in Ls]
    m = [R[L]["mass"] / tm[L] for L in Ls]
    ok = [L for L in Ls if any(T["w_qp"] <= L / 250.0 for T, _ in res[L]["pairs"])]
    ey = [T["e_y"] for L in Ls for T, _ in res[L]["pairs"]]
    qs = [q_rd(p[j], L) for L in Ls for p in res[L]["pairs"] for j in (0, 1)]
    ws = [float(np.median([U["w_qp"] / T["w_qp"] for T, U in res[L]["pairs"]])) for L in Ls]
    return f"""## Key messages
| | |
|---|---|
| **Price of one module type** | +{med(a, "gwp"):.1f} % CO₂ and +{med(a, "cost"):.1f} % cost at {a / 1000:.1f} m, rising to +{med(z, "gwp"):.1f} % and +{med(z, "cost"):.1f} % at {z / 1000:.1f} m (median over the Pareto front, Fig. 3, 4, 7b) |
| **Mass** | unchanged up to {max(L for L in Ls if med(L, "mass") < 0.5) / 1000:.1f} m; +{min(med(L, "mass") for L in Ls if med(L, "mass") >= 0.5):.1f} to +{max(med(L, "mass") for L in Ls):.1f} % once modules need extra layers (Fig. 4c, 7c) |
| **Depends on the design** | up to {spread:.0f} percentage points between designs of one floor; softer, lower-carbon designs pay most (Fig. 7a) |
| **Utilisation** | tailored modules use {eta(a, 0):.2f} to {eta(z, 0):.2f} of their resistance, uniform modules {min(eta(L, 1) for L in Ls):.2f} to {max(eta(L, 1) for L in Ls):.2f} (Fig. 1c, 4d) |
| **Against the RC slab** | the waterbomb emits {min(g):.0f} to {max(g):.0f} % of the RC carbon and weighs {1 / max(m) * 100:.0f} to {1 / min(m) * 100:.0f} % of it; the RC slab costs {min(c):.0f} to {max(c):.0f} % less (Fig. 4, 6) |
| **Load capacity and stiffness** | tailored and uniform carry the same load, $q_{{Rd}}$ = {min(qs):.1f}–{max(qs):.1f} kN/m²; uniform is {100 * (1 - max(ws)):.0f}–{100 * (1 - min(ws)):.0f} % stiffer; $L/250$ is reached on the fronts up to {max(ok) / 1000:.1f} m only (Fig. 3, 4e, 4f) |
| **Open** | every front design has a wide top flange, $e_y$ = {min(ey):.0f} to {max(ey):.0f} mm; whether that is an acceptable module decides whether these fronts replace the size study |
"""
