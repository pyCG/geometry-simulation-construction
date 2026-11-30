"""slab_compare - the comparison of two or more runs of the runs list (user, 2026-11-15): tick the runs on the page, the figures are built.

    summary(rid)     one run in its own process with its inputs (SLAB_FLOOR) and its archive (SLAB_FAMILY): every admissible design, the Pareto front
                     in embodied carbon and design resistance at mid-span, per front design carbon, cost, mass, utilisation, load capacity and the design resistance
                     of every module, and the RC slab of the floor. Saved next to the archive as <family>_compare.json, read again while the archive
                     is unchanged.
    figures(ids)     the figures of the page from the summaries: the fronts, the six quantities per run, the least-carbon design of each run along
                     the span, the whole floor, and the 3-D view (plotly) of load capacity, carbon and cost; every title states what the panel shows.

    python scripts/slab_compare.py <family.csv> <out.json>      the summary, run by summary() with SLAB_FLOOR and SLAB_FAMILY set
"""
import base64
import io
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

RED = "#d03b3b"
GAMMA_Q = 1.5


# ---------------------------------------------------------------- one run, in its own process

def _mass(d):
    """Concrete, textile (fibre and resin) and bolt sets per m2 of floor [kg/m2]."""
    import slab_lca
    t, fa = slab_lca.MODEL["textile"], slab_lca.MODEL["fasteners"]
    mf = lambda s: slab_lca.textile_masses(warp=d["A_f"], spacing=s)[0]  # noqa: E731
    area_l, u = d["ratio"] * d["n_L"], d["share_w"]
    fibre = area_l * (1.0 - u) * mf(d["s_eff"]) + d["ratio_e"] * d["n_E_eff"] * mf(d["s_E_eff"]) + area_l * u * mf(d["s_W"])
    resin = fibre / t["rho_fibre_kg_m3"] * (1.0 - t["fibre_volume_fraction"]) / t["fibre_volume_fraction"] * t["rho_resin_kg_m3"]
    bolts = d["bolts_m2"] * (fa["bolt_kg"] + fa["nut_kg"] + fa["washers_kg"] + fa["inlay_kg"])
    return d["t_eq"] * 1e-3 * 2400.0 + fibre + resin + bolts


def _modules(d, q, L):
    """Per module the stretch [m], M_Rd = M_R - 1.35 g L^2/8 and eta = M_Ed / M_Rd, M_Ed the largest over the stretch."""
    import slab_capacity as sc
    Lm = L / 1000.0
    mo = sc.m_own(sc.GAMMA_C * d["t_eq"] * 1e3, L)
    M = [float(v) for v in str(d["M_mods"]).split(";")]
    out_ = []
    for (y, _, li), m in zip(sc.module_positions(int(d["n_y"]), L), M):
        a, b = sc.module_stretch(y, li, L)
        a, b = a / 1000.0, b / 1000.0
        x = min(max(Lm / 2.0, a), b)
        out_.append((a, b, m - mo, GAMMA_Q * q * x * (Lm - x) / 2.0 / (m - mo)))
    return out_


def _m_mid(mods, L):
    """M_Rd of the module at mid-span [kNm/m]."""
    return next(m for a, b, m, _ in mods if a <= L / 2000.0 <= b)


def _record(r, q, L, w=None):
    """What the figures keep of one design."""
    mods = _modules(r, q, L)
    ell = np.array([b - a for a, b, _, _ in mods])
    eta = np.array([e for *_, e in mods])
    return dict(gwp=r["gwp"], cost=r["cost"], w_qp=w, mass=_mass(r), eta=float((ell * eta).sum() / ell.sum()), eta_max=float(eta.max()),
                q_rd=q / float(eta.max()), cap=max(m for _, _, m, _ in mods), m_mid=_m_mid(mods, L),
                mods=[[round(a, 4), round(b, 4), round(m, 3), round(e, 4)] for a, b, m, e in mods],
                **{k_: r.get(k_) for k_ in ("n_x", "n_y", "L_z", "h", "e_x", "e_y", "e_h", "e_h_mods", "e_h_eff", "h_t", "n_E", "A_f", "n_mods", "s_mods", "t_eq")})


def _summarise(family, out):
    import slab_capacity as sc
    import slab_inputs
    import slab_lca
    import slab_nsga as ns
    import slab_pareto as sp
    import slab_rc_ec2
    i = slab_inputs.load()
    q = float(i["q"])
    L = float(i["L_y"])
    Lm = L / 1000.0
    archive = sp.Archive(family, fresh=False)
    rows = []
    for row, table in archive.rows.values():
        if row.get("status") != "ok" or ns.uls_rule(row) > 0.0:
            continue
        w = ns.w_qp(row, table)
        if math.isfinite(w):
            rows.append((row, w))

    def modules(d):
        return _modules(d, q, L)

    def q_rd(r):
        """The imposed load the design carries, q over the largest utilisation of its modules [kN/m2]."""
        try:
            return q / max(e for *_, e in modules(r))
        except (KeyError, ValueError, ZeroDivisionError):
            return float("nan")

    def m_mid(r):
        """The design resistance M_Rd of the module at mid-span [kNm/m], which decides the failure (user, 2026-11-16)."""
        try:
            return _m_mid(modules(r), L)
        except (KeyError, ValueError, StopIteration):
            return float("nan")

    # the front: least carbon against most resistance at mid-span (user, 2026-11-16: from the moment at mid-span, not the deflection or q_Rd)
    Q = [m_mid(r) for r, _ in rows]
    ok = [j for j, v in enumerate(Q) if math.isfinite(v)]
    F = np.array([[rows[j][0]["gwp"], -Q[j]] for j in ok]) if ok else np.zeros((0, 2))
    keep = [ok[j] for j in np.flatnonzero(_nondominated(F))] if len(F) else []
    front = [_record(rows[k][0], q, L, rows[k][1]) for k in keep]
    front.sort(key=lambda d: d["gwp"])

    cloud = [(round(r["gwp"], 3), round(r["cost"], 2), round(w, 2), round(q_rd(r), 4), round(m, 3)) for (r, w), m in zip(rows, Q)]
    c = slab_rc_ec2.case(i)
    ch = c["checks"]
    m_q = GAMMA_Q * q * Lm**2 / 8.0
    m_g = ch["bending"]["value"] - m_q
    rc = dict(gwp=c["gwp"], cost=c["cost"], mass=c["h"] * 2.5 + c["steel_kg_m2"], h=c["h"], phi=c["phi"], s=c["s"], cap=ch["bending"]["limit"] - m_g,
              q_rd=q * (ch["bending"]["limit"] - m_g) / m_q, bending=ch["bending"]["value"] / ch["bending"]["limit"],
              deflection=ch["deflection"]["value"] / ch["deflection"]["limit"], passes=bool(c["passes"]))
    res = dict(version=VERSION, L_x=float(i["L_x"]), L_y=L, q=q, m_ed_mid=GAMMA_Q * q * Lm**2 / 8.0, reinforcement=str(i.get("reinforcement", "tailored")), n_admissible=len(rows), cloud=cloud, front=front, rc=rc)
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh, default=float)
    os.replace(out + ".tmp", out)


VERSION = 6                                                # 2: every admissible design carries its load capacity q_Rd (user, 2026-11-15)
                                                           # 3: the front is least carbon against most q_Rd, not against w_qp (user, 2026-11-16)
                                                           # 4: ... against most M_Rd at mid-span, the cloud carries it as 5th column (user, 2026-11-16)
                                                           # 5, 6: the front designs keep h_t, e_h of every module


def cache_path(rid):
    import slab_runs as runs
    return runs.family(rid)[:-4] + "_compare.json"


def summary(rid):
    """The summary of a run, computed in a process with the inputs of the run when its archive is newer than the stored one."""
    import slab_runs as runs
    run = runs.get(rid)
    fam = runs.family(rid)
    if run is None or not os.path.exists(fam):
        raise ValueError(f"run {rid} has no designs")
    out = cache_path(rid)
    old = not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(fam)
    if not old:
        with open(out) as fh:
            old = json.load(fh).get("version", 1) < VERSION
    if old:
        values = dict(run["values"])
        env = dict(os.environ, SLAB_FLOOR=json.dumps(values), SLAB_FAMILY=fam)
        p = subprocess.run([sys.executable, __file__, fam, out], env=env, cwd=HERE, capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"summary of run {rid} failed: {p.stderr.strip().splitlines()[-1] if p.stderr.strip() else p.returncode}")
    with open(out) as fh:
        return json.load(fh)


# ---------------------------------------------------------------- uniform pairs: the same modules, only the reinforcement changes

def _pair_one(d):
    """One tailored front design again with uniform reinforcement (SLAB_FLOOR says uniform): the same grid, L_z, h, e_x and e_y, so the same
    module geometry a, b, c, e; the inner level gives n_E, s_F, e_h and h_t anew. None when the uniform design does not carry the floor."""
    import slab_capacity as sc
    import slab_guided as sg
    r = sg.design(d["L_z"], d["h"], d["e_x"], int(d["n_x"]), int(d["n_y"]), int(d["n_E"]), d["A_f"], d["e_y"])
    q = sc.evaluate(r) if r is not None else dict(status="refused")
    if q.get("status") != "ok" or q["M_R"] < sc.m_required(q["L_y"]) - 1e-9:
        return None
    import slab_nsga as ns
    w = ns.w_qp(q, np.asarray(q["w_table"]))
    return dict({k: v for k, v in q.items() if k != "w_table" and not isinstance(v, (dict, list, np.ndarray))}, _w=w if math.isfinite(w) else None)


def _pairs_main(src, out):
    """The pairs of the front of one tailored run, in a process with SLAB_FLOOR set to its inputs with reinforcement = uniform."""
    import multiprocessing as mp
    import time
    import slab_inputs
    i = slab_inputs.load()
    q, L = float(i["q"]), float(i["L_y"])
    with open(src) as fh:
        front = json.load(fh)["front"]
    t0 = time.time()
    with mp.Pool(max(1, min(len(front), (os.cpu_count() or 4) - 2))) as pool:
        res = pool.map(_pair_one, front, chunksize=1)
    pairs = [None if u is None else _record(u, q, L, u.pop("_w")) for u in res]
    with open(out + ".tmp", "w") as fh:
        json.dump(dict(version=PAIRS_VERSION, seconds=time.time() - t0, pairs=pairs), fh, default=float)
    os.replace(out + ".tmp", out)


PAIRS_VERSION = 3


def pairs(rid):
    """[(T, U)] of a tailored run: every front design evaluated again twice with the model of today, tailored T and uniform U, on the same
    modules (user, 2026-11-16). Both again, since the archive of a run starts as a copy of an older guided search, whose rows can come from an
    older model. Pairs of which one side does not carry the floor are dropped. Kept next to the archive as <family>_pairs_<mode>.json."""
    import slab_runs as runs
    summary(rid)
    src = cache_path(rid)
    run = runs.get(rid)
    got = {}
    for mode in ("tailored", "uniform"):
        out = runs.family(rid)[:-4] + f"_pairs_{mode}.json"
        old = not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src)
        if not old:
            with open(out) as fh:
                old = json.load(fh).get("version") != PAIRS_VERSION
        if old:
            env = dict(os.environ, SLAB_FLOOR=json.dumps(dict(run["values"], reinforcement=mode)), SLAB_FAMILY=runs.family(rid))
            p = subprocess.run([sys.executable, __file__, "--pairs", src, out], env=env, cwd=HERE, capture_output=True, text=True)
            if p.returncode:
                raise RuntimeError(f"{mode} pairs of run {rid} failed: {p.stderr.strip().splitlines()[-1] if p.stderr.strip() else p.returncode}")
        with open(out) as fh:
            got[mode] = json.load(fh)["pairs"]
    P = [(T, U) for T, U in zip(got["tailored"], got["uniform"]) if T is not None and U is not None]
    return sorted(P, key=lambda p: p[0]["gwp"])


# ---------------------------------------------------------------- the figures
# One layout for both cases: the ticked runs become series (tailored / uniform when they cover several floors, else one series per run),
# and positions along x (the floor size, else the run). Every panel carries both axis labels; every figure comes with a note on how to read it.

DEFAULT = [f"size_L{L}_{m}_guided" for L in range(3000, 6001, 500) for m in ("tailored", "uniform")]     # the default of the page (user, 2026-11-15)
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")       # categorical, fixed order (dataviz reference)
INK, INK2, GRID, AXIS, REF = "#1b1b1a", "#52514e", "#ebebe7", "#9a9a95", "#3d3d3a"
SERIES_COLOURS = {"tailored": PALETTE[0], "uniform": PALETTE[1]}
GAMMA_Q = 1.5
DPI = 220
W = 10.6                                                   # figure width [in], shown at the width of the page

RC = {"text.usetex": False, "font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
      "font.size": 9.0, "axes.titlesize": 9.4, "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 7.0, "axes.labelsize": 8.8,
      "axes.labelcolor": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
      "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
      "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "xtick.major.size": 3.0, "ytick.major.size": 3.0,
      "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.fontsize": 8.2, "legend.frameon": False, "legend.handlelength": 1.8,
      "lines.solid_capstyle": "round", "figure.facecolor": "white", "savefig.facecolor": "white"}


def label(rid, run, s):
    """The name of the run (slab_runs.name), else floor, reinforcement and method."""
    if run.get("name") or run.get("stored"):
        import slab_runs
        return slab_runs.name(run)
    m = {"guided": "guided", "nsga": "NSGA-II", "ga": "GA", "sa": "SA"}.get(run.get("method"), run.get("method"))
    return f"{s['L_x'] / 1000:g} × {s['L_y'] / 1000:g} m, {s['reinforcement']}, {m}"


def _png(fig):
    """The figure as SVG, base64 (user, 2026-11-15: every plot vector, sharp when zoomed); the text as outlines, so it looks the same in
    every browser without the fonts."""
    import matplotlib
    buf = io.BytesIO()
    with matplotlib.rc_context({"svg.fonttype": "path"}):
        fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.08, dpi=220)   # dpi: the rasterised clouds only
    return base64.b64encode(buf.getvalue()).decode()


def _fig(figsize, *a, **k):
    """A figure outside pyplot, so the backend and the figures of a notebook stay untouched."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=figsize)
    return fig, fig.subplots(*a, **k)


def _pct(a, b):
    return 100.0 * (a / b - 1.0)


def _title(ax, head, finding=""):
    """The panel title alone (user, 2026-11-15: no text in the plots but the titles); the finding stays an argument for the callers."""
    ax.set_title(head, loc="left", color=INK, fontsize=9.2)


def _head(head):
    """'(a) Text' with the panel letter in bold."""
    tag, rest = head.split(") ", 1)
    return f"$\\bf{{{tag})}}$ {rest}"


def _wrap(parts, width=46):
    """Parts joined by ' · ', broken onto a second line when too long for a panel title."""
    out, line = [], ""
    for p in parts:
        t = (line + " · " + p) if line else p
        if len(t) > width and line:
            out.append(line)
            line = p
        else:
            line = t
    return "\n".join(out + [line])


def _dist(ax, x, v, col, w=0.11):
    """Median (dot), middle half (thick bar) and range (thin line) of the values at x."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    q1, q2, q3 = np.percentile(v, (25, 50, 75))
    ax.plot([x, x], [v.min(), v.max()], color=col, lw=1.0, alpha=0.55, zorder=3)
    ax.add_patch(__import__("matplotlib.patches", fromlist=["FancyBboxPatch"]).FancyBboxPatch((x - w / 2, q1), w, max(q3 - q1, 1e-9),
                 boxstyle="round,pad=0,rounding_size=0.02", facecolor=col, alpha=0.30, edgecolor="none", zorder=3))
    ax.plot([x], [q2], marker="o", ms=5.2, mfc="white", mec=col, mew=1.6, zorder=5)
    return q2


class Layout:
    """The ticked runs as series and x positions."""

    def __init__(self, ids, S):
        import slab_runs as runs
        self.S = S
        rr = [runs.get(r) for r in ids]
        key = ["uniform, same modules" if s.get("paired") else f"{s['reinforcement']}, " + {"guided": "guided", "nsga": "NSGA-II", "ga": "GA", "sa": "SA"}.get(r.get("method"), r.get("method"))
               for r, s in zip(rr, S)]
        floors = sorted({s["L_y"] for s in S})
        cells = {}
        ok = len(floors) > 1
        for k, s in zip(key, S):
            ok = ok and (k, s["L_y"]) not in cells
            cells[(k, s["L_y"])] = s
        self.grouped = ok
        if ok:                                             # several floors: x = floor, one series per reinforcement and method
            self.series = list(dict.fromkeys(key))
            self.cells = cells
            self.x = floors
            self.xval = {L: L / 1000.0 for L in floors}
            self.xlab = "floor size  $L_x = L_y$  [m]"
            self.xtick = {L: f"{L / 1000:g}" for L in floors}
            self.names = {k: k for k in self.series}
        else:                                              # one series per run, x = the run
            self.series = [chr(65 + j) for j in range(len(S))]
            self.cells = {(chr(65 + j), j): s for j, s in enumerate(S)}
            self.x = list(range(len(S)))
            self.xval = {j: float(j) for j in self.x}
            self.xlab = "run"
            self.xtick = {j: chr(65 + j) for j in self.x}
            self.names = {chr(65 + j): f"{chr(65 + j)}  {label(r, run, s)}" for j, (r, run, s) in enumerate(zip(ids, rr, S))}
        used = set()
        self.col = {}
        for k in self.series:
            base = k.split(",")[0]
            c = SERIES_COLOURS.get(base) if self.grouped else None
            if c is None or c in used:
                c = next(p for p in PALETTE if p not in used)
            used.add(c)
            self.col[k] = c
        n = len(self.series) if self.grouped else 1
        self.show_rc = True                                # the RC slab as reference; switched off on the page (user, 2026-11-16)
        self.off = {k: ((j - (n - 1) / 2.0) * 0.16 if self.grouped else 0.0) for j, k in enumerate(self.series)}

    def cell(self, k, x):
        s = self.cells.get((k, x))
        return s if s and s["front"] else None

    def floor_of(self, x):
        return x if self.grouped else self.S[x]["L_y"]

    def rc(self, x):
        return next(s for (k, xx), s in self.cells.items() if xx == x)["rc"]

    def axis(self, ax):
        xs = [self.xval[x] for x in self.x]
        ax.set_xticks(xs, [self.xtick[x] for x in self.x])
        pad = 0.35 if self.grouped else 0.6
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_xlabel(self.xlab)


def _medtrend(ax, L, k, xs, ys):
    if L.grouped and len(xs) > 1:
        ax.plot(xs, ys, color=L.col[k], lw=1.0, alpha=0.75, zorder=4)


def _rcline(ax, L, values, marker_open=None):
    if not L.show_rc:
        return
    xs = [L.xval[x] + (0.24 if not L.grouped else 0.0) for x in L.x]
    if L.grouped:
        ax.plot(xs, values, color=REF, lw=1.1, ls=(0, (5, 2.5)), zorder=2)
    ax.scatter(xs, values, marker="s", s=26, color=REF, zorder=4)
    if marker_open is not None:
        xo = [x for x, o in zip(xs, marker_open) if o]
        vo = [v for v, o in zip(values, marker_open) if o]
        ax.scatter(xo, vo, marker="s", s=26, facecolors="white", edgecolors=REF, linewidths=1.1, zorder=5)


def _nondominated(F):
    """Rows of F (n, 2) that no other row beats in both columns, both minimised."""
    o = np.lexsort((F[:, 1], F[:, 0]))
    keep, best = np.zeros(len(F), bool), np.inf
    for j in o:
        if F[j, 1] < best:
            keep[j], best = True, F[j, 1]
    return keep


def fig_fronts(L):
    """Per floor the design resistance M_Rd at mid-span, which decides the failure (user, 2026-11-16), against the embodied carbon of every
    admissible design, resistance up, carbon across, all
    floors in one row: the front is the designs that no other design beats in both, more capacity and less carbon; the red line is the applied
    load q. The capacity axis is shared; each panel has its own carbon range, since the floors lie 10 kg apart and a shared range would flatten
    every front."""
    floors = sorted({L.floor_of(x) for x in L.x})
    nf = len(floors)
    fig, axs = _fig((max(W, 1.75 * nf + 0.9), 3.15), 1, nf, squeeze=False)
    axs = axs[0]
    fig.subplots_adjust(wspace=0.30, top=0.80, bottom=0.19)
    for ax, Fl in zip(axs, floors):
        least, G, Y, Q = {}, [], [], []
        for k in L.series:
            for x in L.x:
                s = L.cell(k, x)
                if s is None or s["L_y"] != Fl:
                    continue
                cl = np.asarray(s["cloud"], float) if s["cloud"] else np.zeros((0, 5))
                cl = cl[np.isfinite(cl[:, 4])][:, [0, 1, 2, 4]] if cl.ndim == 2 and cl.shape[1] > 4 else np.zeros((0, 4))
                if len(cl):                                # column 3 is now M_Rd at mid-span
                    fr = cl[_nondominated(np.c_[cl[:, 0], -cl[:, 3]])]
                    if s.get("now"):                       # evaluated again with the model of today: the line through those designs
                        fr = np.array([(d["gwp"], d["cost"], np.nan, d["m_mid"]) for d in s["front"]])
                        fr = fr[_nondominated(np.c_[fr[:, 0], -fr[:, 3]])]
                    fr = fr[np.argsort(fr[:, 0])]
                    G += list(fr[:, 0])
                    Y += list(fr[:, 3])
                    least[k] = float(cl[:, 0].min())
                    # no cloud of all designs (user, 2026-11-16): only what is compared, the front and its uniform twins
                    ax.plot(fr[:, 0], fr[:, 3], color=L.col[k], lw=1.5, zorder=4, drawstyle="steps-post")
                    ax.plot(fr[:, 0], fr[:, 3], ls="none", marker="o", ms=3.0, mfc="white", mec=L.col[k], mew=1.0, zorder=5)
                Q.append(s["m_ed_mid"])
                if s.get("paired"):                        # each pair of the tailored front line on one horizontal line: same mid-span module, more carbon
                    ndT = _nondominated(np.array([(T["gwp"], -T["m_mid"]) for T in s["pair_T"]]))
                    ndU = _nondominated(np.array([(U["gwp"], -U["m_mid"]) for U in s["front"]]))
                    for T, U in (p for p, a_, b_ in zip(zip(s["pair_T"], s["front"]), ndT, ndU) if a_ and b_):   # both on their lines
                        ax.plot([T["gwp"], U["gwp"]], [T["m_mid"], U["m_mid"]], color=INK2, lw=0.6, alpha=0.6, zorder=3)
        ax.grid(True, axis="both")
        for m in set(Q):
            ax.axhline(m, color=RED, lw=0.9, ls=(0, (4, 2.5)), zorder=2)
        if Y:
            lo, hi = min(Y + Q), max(Y)
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        ks = [k for k in L.series if k in least]
        f = f"{ks[1].split(',')[0]} {_pct(least[ks[1]], least[ks[0]]):+.1f} %" if L.grouped and len(ks) > 1 else f"{len(ks)} run{'s' if len(ks) > 1 else ''}"
        _title(ax, f"$\\bf{{{Fl / 1000:g}\\ m}}$", f)
        if G:
            pad = 0.06 * max(np.ptp(G), 2.0)
            ax.set_xlim(min(G) - pad, max(G) + pad)
    axs[0].set_ylabel("design resistance at mid-span  $M_{Rd}$  [kNm/m]")
    fig.supxlabel("embodied carbon [kg CO$_2$-eq/m²]", fontsize=8.8, y=0.02)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=L.col[k], lw=1.5, marker="o", ms=4, mfc="white", mec=L.col[k]) for k in L.series]
    h += [Line2D([], [], color=INK2, lw=0.6, alpha=0.6)] * any(s.get("paired") for s in L.S) + [Line2D([], [], color=RED, lw=0.9, ls=(0, (4, 2.5)))]
    names = ([f"most resistance for its carbon, {L.names[k]}" if L.grouped else L.names[k] for k in L.series]
             + ["pair: same modules"] * any(s.get("paired") for s in L.S) + ["design moment at mid-span $M_{Ed}$"])
    fig.legend(h, names, loc="upper center", ncol=min(len(h), 5), bbox_to_anchor=(0.5, 1.0), fontsize=8.0, columnspacing=1.4)
    return _png(fig)


def _q(d, k, Fl):
    return d["w_qp"] / (Fl / 250.0) if k == "w" else d[k]


def fig_six(L):
    """Four quantities over the front of every series at every x, the RC slab as reference (load capacity and deflection taken out, user 2026-11-15)."""
    fig, axs = _fig((W, 6.6), 2, 2)
    fig.subplots_adjust(wspace=0.22, hspace=0.42, top=0.88)
    ks = L.series
    a0 = ks[0]

    def change(k):
        if L.grouped and len(ks) < 2:                      # several floors, one series: nothing to compare against
            return ""
        if not L.grouped:
            v = [_pct(float(np.median([_q(d, k, L.floor_of(x)) for d in L.cell(L.series[j], x)["front"]])),
                      float(np.median([_q(d, k, L.floor_of(0)) for d in L.cell(a0, 0)["front"]]))) for j, x in enumerate(L.x[1:], 1) if L.cell(L.series[j], x) and L.cell(a0, 0)]
            return ", ".join(f"{chr(66 + j)} {u:+.1f} %" for j, u in enumerate(v[:4])) + " vs A" if v else ""
        v = []
        for x in L.x:
            a, b = L.cell(a0, x), L.cell(ks[1], x)
            if a and b:
                v.append(_pct(np.median([_q(d, k, x) for d in b["front"]]), np.median([_q(d, k, x) for d in a["front"]])))
        if not v:
            return ""
        b, a = ks[1].split(",")[0], a0.split(",")[0]
        r = f"{min(v):+.0f} %" if round(min(v)) == round(max(v)) else f"{min(v):+.0f} to {max(v):+.0f} %"
        if k == "w":
            lo, hi = sorted((-max(v), -min(v)))
            r = f"{lo:.0f} %" if round(lo) == round(hi) else f"{lo:.0f} to {hi:.0f} %"
            return f"{b}: {r} less deflection than {a}" if max(v) < 0 else f"{b} {r.replace('-', '+')} vs {a}"
        return f"{b} {r} vs {a}"

    rcv = {"gwp": [L.rc(x)["gwp"] for x in L.x], "cost": [L.rc(x)["cost"] for x in L.x], "mass": [L.rc(x)["mass"] for x in L.x],
           "eta": None}
    etas = {k: [float(np.median([d["eta"] for d in L.cell(k, x)["front"]])) for x in L.x if L.cell(k, x)] for k in ks}
    spec = (("gwp", "embodied carbon [kg CO$_2$-eq/m²]", "(a) Embodied carbon", change("gwp")),
            ("cost", "material cost [EUR/m²]", "(b) Material cost", change("cost")),
            ("mass", "mass [kg/m²]", "(c) Mass of the floor per m²", change("mass")),
            ("eta", "mean utilisation  $\\bar\\eta$  [–]", "(d) Utilisation, mean over the modules of a design",
             _wrap([(f"{k.split(',')[0] if L.grouped and len({q.split(',')[0] for q in ks}) == len(ks) else k} "
                     + (f"{min(v):.2f}–{max(v):.2f}" if len(v) > 1 and round(min(v), 2) != round(max(v), 2) else f"{v[0]:.2f}")) for k, v in etas.items() if v])),
            )
    for ax, (k, ylab, head, find) in zip(axs.ravel(), spec):
        for key in ks:
            xs, ys = [], []
            for x in L.x:
                s = L.cell(key, x)
                if s:
                    m = _dist(ax, L.xval[x] + L.off[key], [_q(d, k, L.floor_of(x)) for d in s["front"]], L.col[key])
                    xs.append(L.xval[x] + L.off[key])
                    ys.append(m)
            _medtrend(ax, L, key, xs, ys)
        if rcv[k] is not None:
            _rcline(ax, L, rcv[k])
        if k == "mass" and L.show_rc:                     # log only to fit the RC slab; without it a linear axis shows the differences
            from matplotlib.ticker import NullFormatter, ScalarFormatter
            ax.set_yscale("log")
            mv = [d["mass"] for key in ks for x in L.x if L.cell(key, x) for d in L.cell(key, x)["front"]] + (rcv["mass"] if L.show_rc else [])
            ax.set_yticks([v for v in (25, 50, 100, 200, 400, 800) if 0.5 * min(min(mv), 50) <= v <= 1.6 * max(mv)])
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
        if k == "eta":
            ax.axhline(1.0, color=RED, lw=0.9, ls=(0, (4, 2.5)), zorder=2)
        ax.set_ylabel(ylab)
        L.axis(ax)
        _title(ax, _head(head), find)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=L.col[k], lw=0, marker="o", ms=6, mfc="white", mec=L.col[k], mew=1.6) for k in ks]
    h += [Line2D([], [], color=REF, lw=1.1, ls=(0, (5, 2.5)), marker="s", ms=5)] * L.show_rc + [Line2D([], [], color=RED, lw=0.9, ls=(0, (4, 2.5)))]
    fig.legend(h, [("waterbomb, " + k) if L.grouped else L.names[k] for k in ks] + ["RC slab of the same span"] * L.show_rc + ["fully used, $\\bar\\eta = 1$"],
               loc="upper center", ncol=len(h) if len(h) <= 4 else 3, bbox_to_anchor=(0.5, 1.0), fontsize=8.2, columnspacing=1.4)
    return _png(fig)


def delta_ref(L):
    """The reference series of the changes: tailored when it is ticked (user, 2026-11-16: uniform against tailored), else the first."""
    return next((k for k in L.series if k.split(",")[0] == "tailored"), L.series[0]) if L.grouped else "A"


def fig_delta(L):
    """The change of embodied carbon, material cost and mass of every other series (or run) against the reference, Delta X = X / X_ref - 1,
    all three of the least-carbon design of each run, the single design of the span figure (user, 2026-11-16)."""
    ref = delta_ref(L)
    fig, axs = _fig((W, 3.6), 1, 3)
    fig.subplots_adjust(wspace=0.30, top=0.80, bottom=0.17)
    others = [k for k in L.series if k != ref]
    n = max(len(others), 1) if L.grouped else 1           # run by run: one bar at each run
    xv = sorted(L.xval[x] for x in L.x)
    step = min((b_ - a_ for a_, b_ in zip(xv, xv[1:])), default=1.0)
    bw = 0.62 * min(step, 0.5) / n                                   # the bars of one x share 62 % of the step between two x
    for ax, j, ylab, head in ((axs[0], "gwp", "$\\Delta$ embodied carbon  [%]", "(a) Embodied carbon"),
                              (axs[1], "cost", "$\\Delta$ material cost  [%]", "(b) Material cost"),
                              (axs[2], "mass", "$\\Delta$ mass  [%]", "(c) Mass")):
        V, lab_ = [0.0], []
        for i, k in enumerate(others):
            xs, vs = [], []
            for x in (L.x if L.grouped else [L.x[L.series.index(k)]]):
                a, b = L.cell(ref, x) if L.grouped else L.cell("A", 0), L.cell(k, x)
                if b and b.get("paired"):                  # the pairs on the same modules: the least-carbon pair, and the spread of all
                    xs.append(L.xval[x] + ((i - (n - 1) / 2.0) * bw if L.grouped else 0.0))
                    allv = [_pct(U[j], T[j]) for T, U in zip(b["pair_T"], b["front"])]
                    vs.append(allv[0])
                    ax.plot([xs[-1]] * 2, [min(allv), max(allv)], color=INK, lw=1.0, zorder=5)
                    ax.plot([xs[-1]], [float(np.median(allv))], marker="o", ms=4.6, mfc="white", mec=INK, mew=1.2, zorder=6)
                    V += allv
                elif a and b:
                    xs.append(L.xval[x] + ((i - (n - 1) / 2.0) * bw if L.grouped else 0.0))
                    vs.append(_pct(min(b["front"], key=lambda d: d["gwp"])[j], min(a["front"], key=lambda d: d["gwp"])[j]))
            ax.bar(xs, vs, width=bw * 0.9, color=L.col[k], alpha=0.85, zorder=3)
            lab_.append((xs, vs))
            V += vs
        ax.axhline(0.0, color=INK, lw=0.8, zorder=4)
        lo, hi = min(V), max(V)
        pad = 0.14 * max(hi - lo, 1.0)
        ax.set_ylim(lo - pad, hi + pad)
        for xs, vs in lab_:                                # the value of the bar inside it, at its foot, where no range line runs
            for x_, v in zip(xs, vs):
                if abs(v) > 0.12 * (hi - lo + 2 * pad):
                    ax.text(x_, 0.0, f"{v:+.1f}", rotation=90, ha="center", va="bottom" if v > 0 else "top", fontsize=7.0, color="white", zorder=7)
        ax.grid(True, axis="y")
        ax.set_ylabel(ylab)
        L.axis(ax)
        _title(ax, _head(head))
    from matplotlib.patches import Patch
    one = len({q.split(",")[0] for q in L.series}) == len(L.series)
    lab = [(f"{k.split(',')[0]} against {ref.split(',')[0]}" if one else f"{k} against {ref}") if L.grouped else f"{L.names[k]}  against A" for k in others]
    from matplotlib.lines import Line2D
    h = [Patch(color=L.col[k], alpha=0.85) for k in others]
    if any(L.cell(k, x) and L.cell(k, x).get("paired") for k in others for x in L.x):
        lab = ["least-carbon tailored design and its uniform pair", "all pairs of the Pareto front: median and range"]
        h = h[:1] + [Line2D([], [], color=INK, lw=1.0, marker="o", ms=4.6, mfc="white", mec=INK, mew=1.2)]
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=8.2)
    return _png(fig)


def fig_span(L):
    """The least-carbon design of every series on the largest floor (or of every run) along the span: M_Rd steps over M_Ed and the utilisation."""
    if L.grouped:
        Fl = max(L.x)
        picks = [(k, L.cell(k, Fl)) for k in L.series if L.cell(k, Fl)]
    else:
        picks = [(k, L.cell(k, x)) for k, x in zip(L.series, L.x) if L.cell(k, x)]
    same = len({s["L_y"] for _, s in picks}) == 1
    fig, (a, b) = _fig((W, 3.9), 1, 2, gridspec_kw=dict(width_ratios=[1.3, 1]))
    fig.subplots_adjust(wspace=0.26)
    done = set()
    for j, (k, s) in enumerate(picks):
        Lm = s["L_y"] / 1000.0
        sc_ = 1.0 if same else Lm
        if s["L_y"] not in done:
            y = np.linspace(0, Lm, 240)
            m = GAMMA_Q * s["q"] * y * (Lm - y) / 2.0
            a.fill_between(y / sc_, 0, m, color="#e9e9e4", lw=0, zorder=1)
            a.plot(y / sc_, m, color=INK, lw=1.1, zorder=3)
            done.add(s["L_y"])
        d = s["front"][0]
        xs, ys = [], []
        for y0, y1, mm, e in d["mods"]:
            xs += [y0 / sc_, y1 / sc_]
            ys += [mm, mm]
        a.plot(xs, ys, color=L.col[k], lw=2.0, ls="-" if j == 0 else (0, (5, 2.5)), zorder=4,
               label=f"{(L.names[k] if not L.grouped else k)}: $M_{{Rd,i}}$, {d['gwp']:.1f} kg CO$_2$/m²")
        n = len(d["mods"])
        wbar = 0.8 / len(picks)
        b.bar(np.arange(n) + (j - (len(picks) - 1) / 2.0) * wbar, [e for *_, e in d["mods"]], width=wbar * 0.92, color=L.col[k], alpha=0.85,
              label=f"{(L.names[k] if not L.grouped else k)}: mean $\\bar\\eta$ = {d['eta']:.2f}", zorder=3)
    a.plot([], [], color=INK, lw=1.1, label="$M_{Ed}$, design moment of $1.5\\,q$")
    a.invert_yaxis()
    a.set_xlabel("position along the span  $y$  [m]" if same else "position along the span  $y/L_y$  [–]")
    a.set_ylabel("bending moment  $M$  [kNm/m]  (tension side down)")
    a.grid(True, axis="both")
    _title(a, "$\\bf{(a)}$ Design resistance of the least-carbon design against the design moment",
           f"least-carbon design, {picks[0][1]['L_y'] / 1000:g} m floor" if same else "least-carbon design of every run")
    a.legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=1, fontsize=8.0)
    b.axhline(1.0, color=RED, lw=0.9, ls=(0, (4, 2.5)), zorder=2, label="fully used, $\\eta_i = 1$")
    b.set_ylim(0, 1.12)
    b.set_xlabel("module $i$ along the span (wall – mid-span – wall)")
    b.set_ylabel("utilisation  $\\eta_i = M_{Ed,i}/M_{Rd,i}$  [–]")
    _title(b, "$\\bf{(b)}$ Utilisation of every module of the least-carbon design")
    b.legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=1, fontsize=8.0)
    return _png(fig)


def fig_floor(L):
    """Material cost and mass of the whole floor L_x x L_y over the front of every series at every x, the RC slab as reference."""
    fig, axs = _fig((W, 3.8), 1, 2)
    fig.subplots_adjust(wspace=0.3)
    ratios, costs = [], []
    for ax, k, ylab, head in ((axs[0], "cost", "material cost of the whole floor [kEUR]", "(a) Material cost of the whole floor"),
                              (axs[1], "mass", "mass of the whole floor [t]", "(b) Mass of the whole floor")):
        for key in L.series:
            xs, ys = [], []
            for x in L.x:
                s = L.cell(key, x)
                if s:
                    A = s["L_x"] * s["L_y"] * 1e-6 * 1e-3
                    m = _dist(ax, L.xval[x] + L.off[key], [d[k] * A for d in s["front"]], L.col[key])
                    xs.append(L.xval[x] + L.off[key])
                    ys.append(m)
                    if L.show_rc and (key == L.series[0] or not L.grouped):
                        (ratios if k == "mass" else costs).append(L.rc(x)[k] / float(np.median([d[k] for d in s["front"]])))
            _medtrend(ax, L, key, xs, ys)
        rc_ = []
        for x in L.x:
            s = next(ss for (kk, xx), ss in L.cells.items() if xx == x)
            rc_.append(L.rc(x)[k] * s["L_x"] * s["L_y"] * 1e-9)
        _rcline(ax, L, rc_)
        ax.set_ylabel(ylab)
        L.axis(ax)
        if k == "mass" and L.show_rc:                     # log only to fit the RC slab
            ax.set_yscale("log")
            from matplotlib.ticker import NullFormatter, ScalarFormatter
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            mv = [d["mass"] * s["L_x"] * s["L_y"] * 1e-9 for key in L.series for x in L.x if (s := L.cell(key, x)) for d in s["front"]] + (rc_ if L.show_rc else [])
            ax.set_yticks([v for v in (0.5, 1, 2, 5, 10, 20, 50) if 0.5 * min(mv + [1]) <= v <= 1.6 * max(mv)])
        f = (f"RC slab {min(ratios):.0f} to {max(ratios):.0f} × heavier" if k == "mass" and ratios else
             f"RC slab {100 * (1 - max(costs)):.0f} to {100 * (1 - min(costs)):.0f} % cheaper" if costs and max(costs) < 1 else "")
        _title(ax, _head(head), f)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=L.col[k], lw=0, marker="o", ms=6, mfc="white", mec=L.col[k], mew=1.6) for k in L.series]
    h += [Line2D([], [], color=REF, lw=1.1, ls=(0, (5, 2.5)), marker="s", ms=5)] * L.show_rc
    axs[0].legend(h, [("waterbomb, " + k) if L.grouped else L.names[k] for k in L.series] + ["RC slab"] * L.show_rc, loc="upper left", fontsize=8.0)
    return _png(fig)


def plot3d(L):
    """Load capacity M_Rd at mid-span, embodied carbon and material cost of every front design; plotly, turnable."""
    import plotly.graph_objects as go
    tr = []
    for j, k in enumerate(L.series):
        P = [(x, d) for x in L.x if L.cell(k, x) for d in L.cell(k, x)["front"]]
        if not P:
            continue
        t = [f"floor {L.floor_of(x) / 1000:g} m<br>M_Rd at mid-span {d.get('m_mid', d['cap']):.1f} kNm/m<br>w_qp {'–' if d.get('w_qp') is None else format(d['w_qp'], '.0f')} mm<br>{d['n_x']:.0f} × {d['n_y']:.0f} units" for x, d in P]
        tr.append(go.Scatter3d(x=[d.get("m_mid", d["cap"]) for _, d in P], y=[d["gwp"] for _, d in P], z=[d["cost"] for _, d in P], mode="markers",
                               name=("waterbomb, " + k) if L.grouped else L.names[k], text=t,
                               hovertemplate="%{text}<br>%{y:.1f} kg CO₂-eq/m²<br>%{z:.1f} EUR/m²<extra></extra>",
                               marker=dict(size=3.6, color=L.col[k], symbol="circle" if j == 0 else "diamond", opacity=0.9, line=dict(width=0.5, color="white"))))
    if L.grouped:
        k = L.series[0]
        for x in L.x:
            s = L.cell(k, x)
            if s:
                d = s["front"][0]
                tr.append(go.Scatter3d(x=[d.get("m_mid", d["cap"])], y=[d["gwp"]], z=[d["cost"]], mode="text", text=[f"{x / 1000:g} m"], textposition="middle left",
                                       textfont=dict(size=11, color=INK), showlegend=False, hoverinfo="skip"))
    ax = dict(gridcolor="#e3e3de", zerolinecolor="#cfcfca", backgroundcolor="#fafaf8", showbackground=True, title_font=dict(size=12))
    fig = go.Figure(tr)
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=50, b=0), font=dict(family="STIX Two Text, Georgia, serif", size=12, color=INK), paper_bgcolor="white",
                      title=dict(text="Design resistance at mid-span, embodied carbon and material cost of every front design", font=dict(size=14), x=0.02),
                      legend=dict(x=0.02, y=0.92, bgcolor="rgba(255,255,255,0.85)"),
                      scene=dict(xaxis=dict(title="load capacity M_Rd at mid-span [kNm/m]", **ax), yaxis=dict(title="embodied carbon [kg CO₂-eq/m²]", **ax),
                                 zaxis=dict(title="material cost [EUR/m²]", **ax), camera=dict(eye=dict(x=1.55, y=-1.6, z=0.7)), aspectmode="cube"))
    return fig.to_html(include_plotlyjs=False, full_html=True, config=dict(displaylogo=False))   # the page adds plotly.js (4.6 MB) once


def table(L):
    """One row per x: per series front size, least and median carbon, median cost, mass, utilisation; changes against the first series (or run A)."""
    ks = L.series
    md = lambda s, k: float(np.median([d[k] for d in s["front"]]))  # noqa: E731
    if L.grouped:
        head = ["floor [m]"] + [f"{k}<br>{c}" for k in ks for c in ("front", "least CO₂", "median CO₂", "median EUR", "median kg", "η̄")]
        head += [f"Δ {c}<br>{ks[j].split(',')[0]} vs {ks[0].split(',')[0]}" for j in range(1, len(ks)) for c in ("CO₂", "EUR", "kg")] + ["RC CO₂", "RC EUR", "RC kg"] * L.show_rc
        rows = []
        for x in L.x:
            r = [f"{x / 1000:g}"]
            for k in ks:
                s = L.cell(k, x)
                r += [len(s["front"]), f"{min(d['gwp'] for d in s['front']):.2f}", f"{md(s, 'gwp'):.2f}", f"{md(s, 'cost'):.1f}", f"{md(s, 'mass'):.1f}",
                      f"{md(s, 'eta'):.2f}"] if s else [""] * 6
            for j in range(1, len(ks)):
                a, b = L.cell(ks[0], x), L.cell(ks[j], x)
                r += [f"{_pct(md(b, c), md(a, c)):+.1f} %" for c in ("gwp", "cost", "mass")] if a and b else [""] * 3
            rc = L.rc(x)
            r += [f"{rc['gwp']:.1f}", f"{rc['cost']:.1f}", f"{rc['mass']:.0f}"] * L.show_rc
            rows.append(r)
    else:
        head = ["run", "", "admissible", "front", "least CO₂", "median CO₂", "median EUR", "median kg", "η̄", "M_Rd mid", "w_qp/(L/250)", "Δ CO₂ vs A", "Δ EUR vs A",
                "Δ kg vs A"] + ["RC CO₂", "RC EUR", "RC kg"] * L.show_rc
        rows = []
        A = L.cell("A", 0)
        for j, k in enumerate(ks):
            s = L.cells[(k, j)]
            if not s["front"]:
                rows.append([k, L.names[k][3:], s["n_admissible"], 0] + [""] * (len(head) - 4))
                continue
            w = float(np.median([d["w_qp"] / (s["L_y"] / 250.0) for d in s["front"] if d.get("w_qp") is not None] or [float("nan")]))
            rows.append([k, L.names[k][3:], s["n_admissible"], len(s["front"]), f"{min(d['gwp'] for d in s['front']):.2f}", f"{md(s, 'gwp'):.2f}",
                         f"{md(s, 'cost'):.1f}", f"{md(s, 'mass'):.1f}", f"{md(s, 'eta'):.2f}", f"{float(np.median([d.get('m_mid', d['cap']) for d in s['front']])):.1f}", f"{w:.2f}"]
                        + (["", "", ""] if j == 0 or not A else [f"{_pct(md(s, c), md(A, c)):+.1f} %" for c in ("gwp", "cost", "mass")])
                        + [f"{s['rc']['gwp']:.1f}", f"{s['rc']['cost']:.1f}", f"{s['rc']['mass']:.0f}"] * L.show_rc)
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table class='cmpt'><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def notes(L):
    """How to read each figure, in words, with the numbers of the comparison."""
    ks = L.series
    two = L.grouped and len(ks) > 1
    who = (f"<b style='color:{L.col[ks[0]]}'>{ks[0]}</b> and <b style='color:{L.col[ks[1]]}'>{ks[1]}</b>" if two else
           ", ".join(f"<b style='color:{L.col[k]}'>{k}</b>" for k in ks))
    return dict(
        fronts=("Every faint dot is a waterbomb design that carries the load: each module has at least the resistance its design moment needs. "
                "y is its <b>load capacity</b> q_Rd, the imposed load the floor carries (q over the largest utilisation of its modules), x its embodied "
                "carbon. The red dashed line is the applied load q: no admissible design lies below it, and the band of r1 (resistance at most 5 % "
                "above the design moment) keeps every design close to it, so the dots form a narrow band. The line through the circles links the "
                "designs with the most capacity for their carbon: no other design has both more capacity and less carbon. A line further left "
                f"carries the same load with less carbon. Colours: {who}."
                + (" Tailored: every module gets only the reinforcement its own moment needs. Uniform: one module type everywhere, reinforced for the "
                   "module at mid-span. The gap between the two fronts is the price of one module type." if two else "")),
        six=("For every " + ("floor size" if L.grouped else "run") + " the spread over its Pareto front: the <b>dot</b> is the median design, the "
             "<b>thick bar</b> the middle half of the designs, the <b>thin line</b> the full range. Grey squares: the RC slab of the same span "
             "(EN 1992-1-1, least carbon). (d) Utilisation η = M_Ed / M_Rd per module, averaged over the span: 1 = no spare resistance."),
        span=("Left: the parabola is the design moment M_Ed along the span (drawn downwards, on the tension side). Each step is the design resistance "
              "M_Rd of one module over its stretch of the span. A step close to the parabola uses its material; the gap between a step and the parabola "
              "is resistance that is never needed. Right: the same as utilisation η_i of every module, from the wall over mid-span to the other wall."),
        floor=("The whole floor L_x × L_y: material cost and mass per m² times the floor area. Dot: median of the front, bar: middle half, line: range. "
               "Grey squares: the RC slab of the same span."),
        plot3d=("Every front design as a point: load capacity (moment resistance of the strongest module), embodied carbon and material cost. "
                "Turn the plot with the mouse; hover a point for its floor, load capacity, deflection and grid."))


def paired(ids, S):
    """A uniform run whose floor has a tailored run among the ticked ones is replaced by the uniform pairs of that tailored front: the same
    modules, only the reinforcement changes (user, 2026-11-16). Its front keeps the order of the tailored front, so front[0] is the pair of the
    least-carbon tailored design; pair_T holds the tailored partners."""
    key = lambda s: (s["L_x"], s["L_y"], s["q"])  # noqa: E731
    tail = {key(s): r for r, s in zip(ids, S) if s["reinforcement"] == "tailored"}
    unif = {key(s) for s in S if s["reinforcement"] == "uniform"}
    P = {k: pairs(r) for k, r in tail.items() if k in unif}
    nan = float("nan")
    out = []
    for r, s in zip(ids, S):
        k = key(s)
        if k not in P:
            out.append(s)
        elif s["reinforcement"] == "tailored":                 # the tailored front as evaluated again for the pairs
            out.append(dict(s, now=True, front=[T for T, _ in P[k]]))
        else:
            out.append(dict(s, paired=True, now=True, front=[U for _, U in P[k]], pair_T=[T for T, _ in P[k]], n_admissible=len(P[k]),
                            cloud=[(U["gwp"], U["cost"], nan, U["q_rd"], U["m_mid"]) for _, U in P[k]]))
    return out


def build(ids, rc=True):
    """Everything the page shows for the runs ids, in the order they were ticked; the first series (or run A) is the reference of the changes,
    tailored when it is ticked. rc=False leaves the RC slab out of every figure and the table."""
    import matplotlib
    S = [summary(r) for r in ids]
    S = paired(ids, S)
    L = Layout(ids, S)
    L.show_rc = bool(rc)
    N = notes(L)
    ref = delta_ref(L)
    pr = any(s.get("paired") for s in S)
    dt = ("Uniform against tailored on the same modules (same grid, L_z, h, e_x, e_y; only the reinforcement changes): bar the least-carbon "
          "tailored design and its pair, dot and line median and range over all pairs of the Pareto front" if pr
          else f"Change of carbon, cost and mass against {ref.split(',')[0] if L.grouped else 'run A'}, a single design per run, the least-carbon design")
    with matplotlib.rc_context(RC):
        figs = [dict(title="1  Design resistance at mid-span against embodied carbon" + (", every floor" if L.grouped else ""), png=fig_fronts(L), note=N["fronts"]),
                dict(title="2  " + dt, png=fig_delta(L) if len(L.series) > 1 else "", note=""),
                dict(title="3  Carbon, cost, mass and utilisation of all designs of the Pareto front: median (dot), middle half (bar), range (line)", png=fig_six(L), note=N["six"]),
                dict(title="4  Along the span: a single design, " + ("the least-carbon tailored design and its uniform pair on the same modules" if pr else
                     "the least-carbon design of each " + ("series" if L.grouped else "run")) + (f" ({max(L.x) / 1000:g} m floor)" if L.grouped else ""), png=fig_span(L), note=N["span"]),
                dict(title="5  The whole floor: material cost and mass of all designs of the Pareto front: median (dot), middle half (bar), range (line)", png=fig_floor(L), note=N["floor"])]
    figs = [dict(f, title=f"{j}  " + f["title"].split("  ", 1)[1]) for j, f in enumerate((f for f in figs if f["png"]), 1)]   # numbered as shown
    floors = sorted({s["L_y"] for s in S})
    head = (f"{len(ids)} runs: {len(floors)} floors {floors[0] / 1000:g} to {floors[-1] / 1000:g} m × {len(L.series)} series" if L.grouped
            else f"{len(ids)} runs, A is the reference of the changes")
    return dict(names=[L.names[k] for k in L.series], cols=[L.col[k] for k in L.series], figs=figs, plot3d=plot3d(L), plot3d_note=N["plot3d"],
                table=table(L), head=head, grouped=L.grouped)


if __name__ == "__main__":
    if sys.argv[1] == "--pairs":
        _pairs_main(sys.argv[2], sys.argv[3])
    else:
        _summarise(sys.argv[1], sys.argv[2])
