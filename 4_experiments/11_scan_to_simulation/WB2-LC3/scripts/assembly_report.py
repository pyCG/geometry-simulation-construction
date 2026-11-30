"""Report of the numerical assembly of the scanned modules (scan_assembly.ipynb) -- figures and tables only.

The computation lives in scan_assembly.py (joints, seating, tables, all cached); this module reads it and
draws. Figures are set for a report: every text by LaTeX (Computer Modern, 8 pt), text width W, panels
(a), (b) ..., the finding with numbers from the data as the headline, the run time as 0h00m00s in the lower
right corner. Every figure is also saved as PDF to Output/assembly_report/. Colours: the gap g on coolwarm_r
centred at 0 (red = overlap, white = contact, blue = open); module A beige, its neighbours green; other maps
coolwarm on their true min..max.
"""
import os
import pickle
import time
from functools import wraps

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import TwoSlopeNorm

import scan_pipeline as sp
import scan_assembly as sa

SERIES = "E"
CONTACT = sa.CONTACT              # two faces are in contact when their normal separation is below this [mm]
BEIGE, GREEN = "#e6e2db", "#d7ebd6"          # FILL_MAIN, FILL_GREEN of the papers: module, module assembled to it
BROWN, DGREEN = "#3d3d3d", "#2b911d"          # their lines
RED, BLUE, GREY = "#cc071e", "#00549f", "#8899aa"
# q = (sign of t_x, sign of t_y); in plan x points up and y to the right (as plot_joint)
QNAME = {(1, 1): "upper right", (-1, 1): "lower right", (1, -1): "upper left", (-1, -1): "lower left"}
W = 6.7                           # text width of the report [in]
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Output", "assembly_report")
SAVE = True                       # every figure also as PDF in OUT_DIR
TIMES = {}


# ===================================================================
# LaTeX style
# ===================================================================

def _keep_type1_code0():
    """matplotlib 3.11 drops the maths minus (code 0 of cmsy) from usetex PDFs; fix of
    90_Papers/03_JP_Scan/old/figures/make_point_figures.py, applied only while the bug is there."""
    try:
        from matplotlib import _type1font, dviread
        T = _type1font.Type1Font
        pfb = dviread.PsfontsMap(dviread.find_tex_file("pdftex.map"))[b"cmsy10"].filename
        if "minus" in T(pfb).subset({0}, "AAAAAA+").prop["CharStrings"]:
            return
    except Exception:
        return

    def subset(self, characters, name_prefix):
        characters = frozenset(characters)
        encoding = {c: g for c, g in self.prop["Encoding"].items() if c in characters}
        encoding.setdefault(0, ".notdef")
        todo, done, seen_subrs = set(encoding.values()) | {".notdef"}, set(), {0, 1, 2, 3}
        while todo:
            glyph = todo.pop()
            called_glyphs, called_subrs = _type1font._CharstringSimulator(self).run(glyph)
            todo.update(called_glyphs - done)
            seen_subrs.update(called_subrs)
            done.add(glyph)
        newparts = self._replace(
            [(x, f'/FontName /{name_prefix}{self.prop["FontName"]} def') for x in self._pos["FontName"]]
            + [(self._pos["CharStrings"][0], self._subset_charstrings(done)),
               (self._pos["Subrs"][0], self._subset_subrs(seen_subrs)),
               (self._pos["Encoding"][0], self._postscript_encoding(encoding))]
            + [(x, "") for x in self._pos.get("UniqueID", [])])
        return type(self)((newparts[0], self._encrypt(newparts[1], "eexec"), self.parts[2]))

    T.subset = subset


def style():
    """LaTeX text in the serif of the report; called on import."""
    _keep_type1_code0()
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{bm}",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.titlesize": 9,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.dpi": 130, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "image.cmap": "coolwarm", "pdf.fonttype": 42})


style()


def hms(s):
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def m(x, d=2):
    """A number in maths mode (proper minus sign)."""
    return f"${x:.{d}f}$"


def pc(x, d=1):
    """A share 0..1 as per cent, LaTeX."""
    return f"${100 * x:.{d}f}\\,\\%$"


def _stem(name, args):
    parts = [name]
    for a in args:
        if isinstance(a, tuple):
            parts.append("q" + "".join(f"{v:+d}" for v in a))
        elif isinstance(a, str) and a in sp.SCAN_REGISTRY:
            parts.append(short(a))
        elif isinstance(a, (str, int)) and a != SERIES:
            parts.append(str(a))
    return "_".join(parts)


def timed(fn):
    """Records the run time of a figure or table, writes it into the corner of a figure and saves the figure
    as PDF to OUT_DIR."""
    @wraps(fn)
    def run(*a, **k):
        t0 = time.time()
        out = fn(*a, **k)
        dt = time.time() - t0
        TIMES[fn.__name__] = dt
        if isinstance(out, plt.Figure):
            out.text(1.0, 0.0, f"computed in {hms(dt)}", ha="right", va="bottom", fontsize=5.5, color="0.45")
            if SAVE:
                os.makedirs(OUT_DIR, exist_ok=True)
                out.savefig(os.path.join(OUT_DIR, _stem(fn.__name__, list(a) + list(k.values())) + ".pdf"))
        return out
    return run


def short(name):
    return sp.SCAN_REGISTRY[name]["specimen"]


def pair(a, b):
    return f"{short(a)}--{short(b)}"


def _k3d_tex(s):
    """k3d typesets its text with KaTeX: plain words go in \\text{}, per cent signs escaped."""
    return "\\text{" + s.replace("%", "\\%") + "}"




# ===================================================================
# data: every joint of the series at the start and assembled (scan_assembly.fit)
# ===================================================================

STATES = ("start", "assembled")


def keys(series=SERIES):
    """(A, B, q) of every joint of the series."""
    R = sa.assembled_table(series)
    return list(R[["A", "B", "q"]].itertuples(index=False, name=None))


def _tq(q):
    """The vector s_h from the centre of A to the centre of B at q (sa.neighbor_transform)."""
    return sa.neighbor_transform(q)[:3, 3]


def _neighbors(name_a, series=SERIES):
    names = sa.modules(series)
    others = [n for n in names if n != name_a]
    i = names.index(name_a)
    return {q: others[(i + k) % len(others)] for k, q in enumerate(sa.QUARTERS)}


def joint_state(a, b, q, state="assembled"):
    """The joint of A and B with B at t_q, at the start (the design position) or assembled (sa.fit), scan spikes
    removed, the 4x4 transform that carries the aligned scan of B into that state and the pairs of faces of the
    fine ray grid (None at the start). Columns added: z_up (bottom of the upper facet), z0_lo (top of the lower
    facet in S_0), face ("bearing" where B lies on A, "under" where B lies under A). Returns (J, T, P)."""
    r = sa.fit(a, b, q)
    J0 = sa.joint(a, b, q)
    c = J0[["x", "y", "z"]].to_numpy().mean(0)                  # centroid of the motion
    T = sa.neighbor_transform(q)                                # B placed at q (Sec. 2.2)
    if state == "start":
        J = J0[~J0["k"].isin(r["J"]["k"][r["J"]["spike"]])].copy()
        P = None
    else:
        _, J, P = sa.assembled(a, b, q)
        T = sa._rigid(r["v"], c) @ T
    D = sa.design_joints(q)
    J["z_up"] = J["z"] + J["g"]
    J["z0_lo"] = D["lo_top"].to_numpy()[J["k"].to_numpy()]
    J["face"] = np.where(J["below"] == "A", "bearing", "under")
    return J, T, P


def contact_zones(J):
    return sa.contact_zones(J)


def verdicts(series=SERIES):
    """One row per joint after the assembly (sa.assembled_table), with the pair label and where the faces touch."""
    V = sa.assembled_table(series).copy()
    V["pair"] = [f"{short(a)}-{short(b)}" for a, b in zip(V["A"], V["B"])]
    f, w = V["contact_faces"] > 0, V["contact_walls"] > 0
    V["how"] = np.select([f & w, w, f], ["faces and walls", "walls", "faces"], "none")
    return V


_MEM = {}


def _all(state="assembled", series=SERIES):
    """All joint points of the series in one state, with A, B, q (kept in memory)."""
    if (state, series) in _MEM:
        return _MEM[(state, series)]
    out = []
    for a, b, q in keys(series):
        J, _, _ = joint_state(a, b, q, state)
        out.append(J.assign(A=a, B=b, q=[q] * len(J)))
    _MEM[(state, series)] = pd.concat(out, ignore_index=True)
    return _MEM[(state, series)]


# ===================================================================
# key messages (HTML table)
# ===================================================================

@timed
def key_messages(series=SERIES):
    """The findings of the report in one table, every number from the caches, with the figure that shows it."""
    V = verdicts(series)
    Ja = _all("assembled", series)
    big = V.loc[V["d"].idxmax()]
    mv = V[V["d"] > 0.05]
    nc = V["converged"].sum()
    rows = [
        ("Do they assemble?", f"{nc} of {len(V)} joints without any overlap deeper than {sa.TOL} mm on the fine ray grid, "
                              f"neither at the faces nor in the slits; the deepest remaining overlap is "
                              f"{-V['min_gn'].min():.2f} mm", "Fig. A (a), Fig. 8"),
        ("Does contact take place?", f"not required; {(V['contact_pairs'] > 0).sum()} joints touch somewhere: "
                                     f"{(V['how'] == 'faces and walls').sum()} at flat and steep faces, "
                                     f"{(V['how'] == 'walls').sum()} at steep faces only (slits, creases), "
                                     f"{(V['how'] == 'faces').sum()} at flat faces only, {(V['how'] == 'none').sum()} nowhere", "Fig. A (b), Fig. 5"),
        ("How much gap?", f"at the joint points median {Ja['g'].median():.2f} mm (where B lies on A "
                          f"{Ja.loc[Ja['face'] == 'bearing', 'g'].median():.2f} mm, under A "
                          f"{Ja.loc[Ja['face'] == 'under', 'g'].median():.2f} mm); 95 % of the points below "
                          f"{Ja['g'].quantile(0.95):.1f} mm", "Fig. A (c), sections"),
        ("Motion from the design position", f"{len(mv)} joints move; median {mv['d'].median():.2f} mm and "
                                            f"{mv['rot_deg'].median():.2f} deg, max {V['d'].max():.2f} mm "
                                            f"({big['pair']}, B {QNAME[big['q']]} of A) and {V['rot_deg'].max():.2f} deg",
         "Figs. 3, 8, 9"),
        ("Joints evaluated", f"{len(V)} = {V['pair'].nunique()} pairs x 4 positions, median {int(V['n'].median())} "
                             f"joint points per joint (grid {sa.GRID:.0f} mm)", "Fig. 1"),
        ("Scan spikes", f"{100 * V['spikes'].sum() / V['n_all'].sum():.1f} % of the joint points excluded as isolated "
                        f"folds of the scan mesh", "App. A"),
        ("Computation", f"{V['seconds'].sum() / 3600:.1f} h of computing over the {len(V)} joints, median "
                        f"{hms(V['seconds'].median())} per joint", "App. C"),
    ]
    return pd.DataFrame(rows, columns=["finding", "value", "shown in"]).style.hide(axis="index") \
        .set_properties(**{"text-align": "left"})


# ===================================================================
# shared drawing helpers
# ===================================================================

def _g_norm(g):
    return TwoSlopeNorm(0.0, min(float(np.min(g)), -0.1), max(float(np.max(g)), 0.1))


def _outline(ax, t=(0.0, 0.0), color=BEIGE, alpha=1.0, z=0):
    """S_0 in plan (y right, x up, as plot_joint), shifted by t."""
    s0 = sp.cast_mesh()
    v = s0.vertices[s0.faces][:, :, [1, 0]] + np.array([t[1], t[0]])
    ax.add_collection(PolyCollection(v, facecolor=color, edgecolor="none", alpha=alpha, zorder=z, rasterized=True))


def _edge(ax, t=(0.0, 0.0), color=BROWN, lw=0.8, z=6):
    """Plan outline of S_0 (silhouette), shifted by t."""
    from trimesh.path.polygons import projected
    p = projected(sp.cast_mesh(), normal=[0, 0, 1])
    for ring in [p.exterior] + list(p.interiors):
        xy = np.asarray(ring.coords)
        ax.plot(xy[:, 1] + t[1], xy[:, 0] + t[0], color=color, lw=lw, zorder=z)


def _zoom(ax, J, pad=60.0):
    ax.set_xlim(J["y"].min() - pad, J["y"].max() + pad)
    ax.set_ylim(J["x"].min() - pad, J["x"].max() + pad)


def _plan(ax, xlabel=True, ylabel=True):
    ax.set_aspect("equal")
    if xlabel:
        ax.set_xlabel(r"$y$ [mm]")
    if ylabel:
        ax.set_ylabel(r"$x$ [mm]")


def _cbar(fig, mappable, ax, label, **kw):
    cb = fig.colorbar(mappable, ax=ax, **kw)
    cb.set_label(label)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=2)
    return cb


GLAB = r"gap $g^{\mathrm{r}}$ [mm]"
WHAT = {"start": "at the start", "assembled": "assembled"}
HOW = [("faces and walls", BLUE, "contact at flat and steep faces"),
       ("walls", RED, "contact at steep faces only (slits, creases)"),
       ("faces", GREEN, "contact at flat faces only"),
       ("none", GREY, "no contact")]


def _contacts(ax, J, s=2.0):
    c = J[J["g"] < CONTACT]
    ax.scatter(c["y"], c["x"], s=s, c="k", lw=0, zorder=5, rasterized=True)


# ===================================================================
# Fig. A -- the answer: assembly, contact, gap
# ===================================================================

@timed
def fig_answer(series=SERIES):
    """The three answers for all joints: do they assemble (motion and remaining overlap), do the faces touch
    (where), how much gap is left at the joint points."""
    V = verdicts(series)
    n = len(V)
    fig, axs = plt.subplots(2, 2, figsize=(W, 0.72 * W))
    ax = axs[0, 0]
    mv = V.loc[V["d"] > 0.05, "d"]
    ax.hist(V["d"], bins=np.linspace(0, V["d"].max() * 1.02, 30), color=GREY)
    ax.axvline(mv.median(), color="k", ls="--", lw=0.6)
    ax.set_xlabel(r"translation from the design position $|\bm{d}|$ [mm]"); ax.set_ylabel("joints")
    ax.set_title(f"(a) Do they assemble? {V['converged'].sum()} of {n} without overlap,\n{len(mv)} move, by a median "
                 f"{m(mv.median())} mm", fontsize=8)
    ax = axs[0, 1]
    cnt = [(V["how"] == c).sum() for c, _, _ in HOW]
    ax.bar(range(len(HOW)), cnt, color=[c for _, c, _ in HOW], width=0.6)
    for k, cc in enumerate(cnt):
        ax.text(k, cc + 1.5, f"{cc}", ha="center", fontsize=7)
    ax.set_xticks(range(len(HOW)), ["flat and\nsteep faces", "steep faces\nonly", "flat faces\nonly", "none"], fontsize=6.5)
    ax.set_ylabel("joints"); ax.set_ylim(0, max(cnt) * 1.15)
    ax.set_title(f"(b) Do the faces touch? Not required; {(V['contact_pairs'] > 0).sum()} of {n} joints do", fontsize=8)
    ax = axs[1, 0]
    Ja = _all("assembled", series)
    g0 = Ja["g0"].median()
    bins = np.linspace(0, Ja["g"].quantile(0.995), 70)
    for face, c, lab in (("bearing", RED, r"$B$ on $A$"), ("under", BLUE, r"$B$ under $A$")):
        gg = Ja.loc[Ja["face"] == face, "g"]
        ax.hist(gg, bins=bins, color=c, alpha=0.55, label=f"{lab}: median {m(gg.median())} mm")
    ax.axvline(g0, color="k", ls="--", lw=0.6)
    ax.annotate(f"$g_0 = {g0:.1f}$ mm", xy=(g0, 0.55), xycoords=("data", "axes fraction"), xytext=(3, 0),
                textcoords="offset points", va="top", fontsize=6.5)
    ax.set_xlabel(r"gap at the joint points [mm]"); ax.set_ylabel("joint points"); ax.legend(loc="upper right")
    ax.set_title(f"(c) How much gap? Median {m(Ja['g'].median())} mm, 95\\,\\% below {m(Ja['g'].quantile(0.95), 1)} mm",
                 fontsize=8)
    ax = axs[1, 1]
    for cat, c, lab in HOW:
        Wd = V[V["how"] == cat]
        ax.scatter(Wd["contact_walls"], Wd["contact_faces"], color=c, s=6, lw=0, label=lab)
    ax.legend(loc="upper right", fontsize=6, handletextpad=0.2)
    ax.set_xlabel("contact pairs at steep faces"); ax.set_ylabel("contact pairs at flat faces")
    ax.set_title("(d) where the faces touch, per joint", fontsize=8)
    fig.suptitle(f"{V['converged'].sum()} of {n} joints assemble without overlap; {(V['contact_pairs'] > 0).sum()} touch, "
                 f"mostly at steep faces,\nand the joints keep a median gap of {m(Ja['g'].median())} mm", y=1.0)
    fig.tight_layout()
    return fig


# ===================================================================
# Fig. 1 -- the assembly in plan
# ===================================================================

@timed
def fig_layout(name_a, neighbors=None, state="assembled"):
    """A and its four diagonal neighbours in plan, the joints coloured by the gap in the given state, contact
    points black."""
    nb = neighbors or _neighbors(name_a)
    Js = {q: joint_state(name_a, b, q, state)[0] for q, b in nb.items()}
    g = np.concatenate([J["g"] for J in Js.values()])
    norm = _g_norm(g)
    fig, ax = plt.subplots(figsize=(W, 0.62 * W))
    _outline(ax, color=BEIGE, z=0)
    for q, b in nb.items():
        t = _tq(q)
        _outline(ax, t, color=GREEN, alpha=0.75, z=1)
        ax.annotate("", xy=(t[1], t[0]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="k", lw=0.6),
                    zorder=4)
        ax.text(t[1], t[0], f"$B$ = {short(b)}\n" + r"$\bm{t}_q$" + f", $q = ({q[0]:+d}, {q[1]:+d})$",
                ha="center", va="center", fontsize=7, zorder=9,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", lw=0.4))
    for q, J in Js.items():
        sc = ax.scatter(J["y"], J["x"], c=J["g"], cmap="coolwarm_r", norm=norm, s=0.4, lw=0, zorder=3,
                        rasterized=True)
        _contacts(ax, J, s=1.2)
    _edge(ax, lw=1.0)
    ax.text(0, 0, f"$A$ = {short(name_a)}", ha="center", va="center", fontsize=7.5, zorder=9,
            bbox=dict(boxstyle="round,pad=0.25", fc=BEIGE, ec=BROWN, lw=0.6))
    ax.autoscale_view()
    _plan(ax)
    _cbar(fig, sc, ax, GLAB + ", black: contact", shrink=0.75, pad=0.02)
    ax.set_title(f"{short(name_a)} with four scanned neighbours, {WHAT[state]}: contact at {pc((g < CONTACT).mean())} "
                 f"of the {len(g)} joint points,\nmedian gap {m(np.median(g))} mm", fontsize=8.5)
    fig.tight_layout()
    return fig


# ===================================================================
# Fig. 3 -- every joint: matrices A x B per position
# ===================================================================

def _matrix(T, col, scale=1.0):
    names = sorted(set(T["A"]) | set(T["B"]))
    M = {q: np.full((len(names), len(names)), np.nan) for q in sa.QUARTERS}
    for r in T.itertuples():
        M[r.q][names.index(r.A), names.index(r.B)] = scale * getattr(r, col)
    return [short(n) for n in names], M


@timed
def fig_matrices(series=SERIES):
    """Seating motion, contact and gap for every pair (row A, column B) and each of the four positions of B."""
    T = verdicts(series)
    rows = [("d", 1.0, r"seating translation" + "\n" + r"$|\bm{d}|$ [mm]", "{:.1f}"),
            ("rot_deg", 1.0, r"seating rotation" + "\n" + r"$|\bm{\omega}|$ [$^\circ$]", "{:.2f}"),
            ("contact", 100.0, r"contact at the" + "\n" + r"joint points [\%]", "{:.1f}"),
            ("g_med", 1.0, r"median gap at the" + "\n" + r"joint points [mm]", "{:.1f}")]
    fig, axs = plt.subplots(len(rows), 4, figsize=(W, 1.02 * W))
    for i, (col, sc, lab, fmt) in enumerate(rows):
        lbl, M = _matrix(T, col, sc)
        allv = np.concatenate([mm[~np.isnan(mm)] for mm in M.values()])
        for j, q in enumerate(sa.QUARTERS):
            ax = axs[i, j]
            im = ax.imshow(M[q], cmap="coolwarm", vmin=allv.min(), vmax=allv.max())
            for (r, c), val in np.ndenumerate(M[q]):
                if not np.isnan(val):
                    ax.text(c, r, fmt.format(val), ha="center", va="center", fontsize=3.6)
            ax.set_xticks(range(len(lbl)), lbl if i == len(rows) - 1 else [], rotation=90, fontsize=5)
            ax.set_yticks(range(len(lbl)), lbl if j == 0 else [], fontsize=5)
            ax.tick_params(length=1.5, width=0.4)
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if i == 0:
                ax.set_title(f"$B$ {QNAME[q]} of $A$", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(r"$A$", fontsize=7)
            if i == len(rows) - 1:
                ax.set_xlabel(r"$B$", fontsize=7)
        cb = _cbar(fig, im, axs[i, :], lab, shrink=0.9, pad=0.015)
        cb.ax.yaxis.label.set_size(6.5)
        cb.ax.tick_params(labelsize=6)
    mv = T[T["d"] > 0.05]
    fig.suptitle(f"Every joint: assembled, $B$ moves a median {m(mv['d'].median())} mm and turns {m(mv['rot_deg'].median())}"
                 + r"$^\circ$" + f"; it touches at {pc(T['contact'].median())} of the joint points and keeps "
                 f"{m(T['g_med'].median())} mm", y=0.995)
    return fig


# ===================================================================
# Fig. 4 -- every joint in plan
# ===================================================================

@timed
def fig_all_joints(q, state="assembled", series=SERIES):
    """The gap in plan for all pairs at the position q (one panel per pair, sorted by the contact), on one shared
    scale; contact points black."""
    items = [((a, b, qq), joint_state(a, b, qq, state)[0]) for (a, b, qq) in keys(series) if qq == q]
    items.sort(key=lambda it: -(it[1]["g"] < CONTACT).mean())
    g = np.concatenate([J["g"] for _, J in items])
    norm = _g_norm(g)
    nc = 6
    nr = int(np.ceil(len(items) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(W, 0.62 * W))
    fig.subplots_adjust(left=0.0, right=0.9, top=0.9, bottom=0.0, wspace=0.03, hspace=0.3)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, ((a, b, _), J) in zip(axs.ravel(), items):
        ax.scatter(J["y"], J["x"], c=J["g"], cmap="coolwarm_r", norm=norm, s=0.08, lw=0, rasterized=True)
        _contacts(ax, J, s=0.6)
        ax.set_title(f"{pair(a, b)}: {sa.contact_zones(J).max()} zones, {m(J['g'].median(), 1)} mm", fontsize=5.5,
                     pad=1.5)
        ax.set_aspect("equal")
    sm = plt.cm.ScalarMappable(norm=norm, cmap="coolwarm_r")
    _cbar(fig, sm, None, GLAB.replace("g^{\\mathrm{r}}", "g") + f", {WHAT[state]}", cax=fig.add_axes([0.92, 0.2, 0.012, 0.6]))
    fig.suptitle(f"$B$ {QNAME[q]} of $A$, {WHAT[state]}: contact (black) at {pc((g < CONTACT).mean())} of the points, "
                 f"median gap {m(np.median(g))} mm\n(panel: pair, contact zones, median gap)", y=0.995)
    return fig


# ===================================================================
# Fig. 5 -- where the modules touch
# ===================================================================

@timed
def fig_where(series=SERIES):
    """Where the assembled modules touch. (a) Plan of A with its four joint zones: at every joint point the share
    of the pairs in contact there; (b) the contact pairs of every joint, at faces and at slit walls, sorted."""
    from matplotlib.colors import LinearSegmentedColormap
    V = verdicts(series)
    reds = LinearSegmentedColormap.from_list("reds", plt.get_cmap("coolwarm")(np.linspace(0.5, 1.0, 64)))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(W, 0.95 * W), gridspec_kw=dict(height_ratios=[2.2, 1]))
    _outline(ax, color=BEIGE, z=0)
    for q in sa.QUARTERS:
        _outline(ax, _tq(q), color=GREEN, alpha=0.18, z=1)
    _edge(ax, lw=0.9)
    zones = []
    for q in sa.QUARTERS:
        D = sa.design_joints(q)
        cnt, tot = np.zeros(len(D)), np.zeros(len(D))
        for (a, b, qq) in keys(series):
            if qq != q:
                continue
            J, _, _ = joint_state(a, b, qq, "assembled")
            k = J["k"].to_numpy()
            tot[k] += 1
            cnt[k] += (J["g"] < CONTACT).to_numpy()
        ok = tot >= 0.5 * np.median(tot[tot > 0])
        zones.append((q, D, np.where(ok, cnt / np.maximum(tot, 1), np.nan)))
    smax = max(max(np.nanmax(s_) for _, _, s_ in zones), 0.05)
    for q, D, share in zones:
        ok = ~np.isnan(share)
        o = np.argsort(share[ok])
        ax.scatter(D["y"].to_numpy()[ok][o], D["x"].to_numpy()[ok][o], c=share[ok][o], cmap=reds, vmin=0, vmax=smax,
                   s=2.2, lw=0, zorder=3, rasterized=True)
        for face, txt in (("A", r"$B$ on $A$"), ("B", r"$B$ under $A$")):
            F = D[D["below"] == face]
            ax.annotate(txt, xy=(F["y"].median(), F["x"].median()), ha="center", va="center", fontsize=5.8, zorder=8,
                        color="0.25")
        t = _tq(q)
        ax.text(0.5 * t[1], 0.5 * t[0] + np.sign(t[0]) * 150, f"$B$ {QNAME[q]}", ha="center", va="center",
                fontsize=6.5, color=DGREEN, zorder=8)
    ax.set_xlim(-560, 560); ax.set_ylim(-400, 400)
    _plan(ax)
    sm = plt.cm.ScalarMappable(cmap=reds, norm=plt.Normalize(0, 100 * smax))
    _cbar(fig, sm, ax, r"pairs in contact at the point [\%]", shrink=0.8, pad=0.02)
    ax.set_title(r"(a) module $A$ with its four joint zones: at every joint point the share of the pairs in contact",
                 fontsize=7.5)
    Vs = V.sort_values("contact_pairs", ascending=False).reset_index(drop=True)
    x_ = np.arange(len(Vs))
    bx.bar(x_, Vs["contact_walls"], color=RED, width=0.85, label="at steep faces (slits, creases)")
    bx.bar(x_, Vs["contact_faces"], bottom=Vs["contact_walls"], color=BLUE, width=0.85, label="at flat faces")
    bx.set_xlim(-1, len(Vs)); bx.set_xticks([])
    bx.set_xlabel(f"the {len(Vs)} joints, sorted"); bx.set_ylabel("contact pairs")
    bx.legend(loc="upper right", fontsize=6.3)
    bx.set_title(f"(b) contact pairs per joint: median {int(Vs['contact_pairs'].median())}, "
                 f"{pc(Vs['contact_walls'].sum() / max(Vs['contact_pairs'].sum(), 1), 0)} of them at steep faces",
                 fontsize=7.5)
    fig.suptitle("Assembled, the modules touch mostly at steep faces (slits, creases), at a few places of the flat faces",
                 y=0.995)
    fig.tight_layout()
    return fig


# ===================================================================
# Fig. 7 -- the gap at the start and assembled
# ===================================================================

@timed
def fig_gap(series=SERIES):
    """Distribution of the gap at the joint points, at the start against assembled, and per position of B."""
    Js, Ja = _all("start", series), _all("assembled", series)
    gs, ga = Js["g"].to_numpy(), Ja["g"].to_numpy()
    g0 = Ja["g0"].median()
    fig, axs = plt.subplots(1, 2, figsize=(W, 0.36 * W), gridspec_kw=dict(width_ratios=[1.35, 1]))
    bins = np.linspace(min(gs.min(), ga.min()), max(gs.max(), ga.max()), 110)
    ax = axs[0]
    ax.hist(gs, bins=bins, color=GREY, alpha=0.8, label=f"start, median {m(np.median(gs))} mm")
    ax.hist(ga, bins=bins, histtype="step", color=RED, lw=1.0, label=f"assembled, median {m(np.median(ga))} mm")
    ax.axvline(0, color="k", lw=0.6); ax.axvline(g0, color="k", ls="--", lw=0.6)
    ax.set_yscale("log"); ax.set_xlabel(r"gap at the joint points [mm]"); ax.set_ylabel("joint points")
    ax.legend(loc="upper right")
    ax.annotate(f"$g_0 = {g0:.1f}$ mm", xy=(g0, 0.03), xycoords=("data", "axes fraction"), xytext=(3, 0),
                textcoords="offset points", fontsize=6.5)
    ax.set_title(f"(a) overlap ($g<0$): {pc((gs < 0).mean(), 1)} of the points at the start, "
                 f"{pc((ga < -sa.TOL).mean(), 2)} assembled", fontsize=7.5)
    ax = axs[1]
    for i, q in enumerate(sa.QUARTERS):
        a = Js.loc[Js["q"].apply(lambda v: v == q), "g"]
        b = Ja.loc[Ja["q"].apply(lambda v: v == q), "g"]
        bp = ax.boxplot([a, b], positions=[3 * i, 3 * i + 1], widths=0.8, showfliers=False, patch_artist=True,
                        whis=(5, 95), medianprops=dict(color="k", lw=0.8), boxprops=dict(lw=0.5),
                        whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
        for p_, c in zip(bp["boxes"], (GREY, RED)):
            p_.set_facecolor(c); p_.set_alpha(0.7)
    ax.axhline(g0, color="k", ls="--", lw=0.6); ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks([3 * i + 0.5 for i in range(4)], [QNAME[q].replace(" ", "\n") for q in sa.QUARTERS], fontsize=6.5)
    ax.set_ylabel(r"gap [mm]")
    ax.set_title(r"(b) per position of $B$: grey start, red assembled;" + "\n" + r"box 25--75\,\%, whiskers 5--95\,\%",
                 fontsize=7.5)
    fig.suptitle(f"Assembled, the joints keep a median gap of {m(np.median(ga))} mm of the {m(g0, 1)} mm tolerance",
                 y=1.0)
    fig.tight_layout()
    return fig


# ===================================================================
# Fig. 8 -- the seating motion and the drop
# ===================================================================

@timed
def fig_seating(series=SERIES):
    """The rigid motion that assembles B with A for every joint, in plan and as size against rotation, and the
    deepest remaining overlap against the translation, coloured by the position q."""
    T = verdicts(series)
    cols = {q: c for q, c in zip(sa.QUARTERS, plt.get_cmap("coolwarm")(np.linspace(0.05, 0.95, 4)))}
    fig, axs = plt.subplots(1, 3, figsize=(W, 0.34 * W))
    for q in sa.QUARTERS:
        Tq = T[T["q"].apply(lambda v: v == q)]
        kw = dict(s=6, color=cols[q], lw=0)
        axs[0].scatter(Tq["dy"], Tq["dx"], label=QNAME[q], **kw)
        axs[1].scatter(Tq["d"], Tq["rot_deg"], **kw)
        axs[2].scatter(Tq["d"], Tq["min_gn"], **kw)
    axs[0].axhline(0, color="0.6", lw=0.4); axs[0].axvline(0, color="0.6", lw=0.4)
    axs[0].set_xlabel(r"$d_y$ [mm]"); axs[0].set_ylabel(r"$d_x$ [mm]")
    axs[0].legend(title=r"$B$ of $A$", title_fontsize=6.5, fontsize=6, handletextpad=0.2, loc="lower left")
    axs[0].set_title(f"(a) in plan: median $|d_y|$ {m(T['dy'].abs().median())}, $|d_x|$ "
                     f"{m(T['dx'].abs().median())} mm", fontsize=7.5)
    axs[1].set_xlabel(r"$|\bm{d}|$ [mm]"); axs[1].set_ylabel(r"rotation $|\bm{\omega}|$ [$^\circ$]")
    axs[1].set_title(f"(b) max {m(T['d'].max())} mm and {m(T['rot_deg'].max())}" + r"$^\circ$", fontsize=7.5)
    axs[2].axhline(-sa.TOL, color="k", lw=0.5, ls="--")
    axs[2].set_xlabel(r"$|\bm{d}|$ [mm]"); axs[2].set_ylabel(r"smallest $g_n$ [mm]")
    axs[2].set_title(f"(c) remaining overlap: {T['converged'].sum()} of {len(T)} within {sa.TOL} mm", fontsize=7.5)
    mv = T[T["d"] > 0.05]
    fig.suptitle(f"The assembly moves $B$ in {len(mv)} joints, by a median {m(mv['d'].median())} mm and "
                 f"{m(mv['rot_deg'].median())}" + r"$^\circ$, mostly along $x$ out of the slits", y=1.0)
    fig.tight_layout()
    return fig


# ===================================================================
# Fig. 9 -- the joints that move most, at the start and assembled
# ===================================================================

def _face_labels(ax, J):
    """Name the two faces of a joint in plan where their points lie."""
    for face, txt in (("bearing", r"$B$ lies on $A$"), ("under", r"$B$ lies under $A$")):
        F = J[J["face"] == face]
        if len(F):
            ax.annotate(txt, xy=(F["y"].median(), F["x"].median()), ha="center", va="center", fontsize=6.5,
                        zorder=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.5", lw=0.4, alpha=0.9))


@timed
def fig_largest(series=SERIES, rank=0):
    """The joint with the largest motion (rank 0; 1 = second ...): gap in plan at the start and assembled,
    contact circled, the two faces named."""
    V = verdicts(series).sort_values("d", ascending=False).reset_index(drop=True)
    r = V.iloc[rank]
    Js, _, _ = joint_state(r["A"], r["B"], r["q"], "start")
    Ja, _, _ = joint_state(r["A"], r["B"], r["q"], "assembled")
    norm = _g_norm(np.concatenate([Js["g"], Ja["g"]]))
    fig, axs = plt.subplots(1, 2, figsize=(W, 0.36 * W))
    fig.subplots_adjust(wspace=0.12, top=0.78, bottom=0.14)
    for k, (ax, JJ, lab) in enumerate(((axs[0], Js, "start"), (axs[1], Ja, "assembled"))):
        _outline(ax, color=BEIGE, alpha=0.5, z=0)
        _outline(ax, _tq(r["q"]), color=GREEN, alpha=0.4, z=1)
        sc = ax.scatter(JJ["y"], JJ["x"], c=JJ["g"], cmap="coolwarm_r", norm=norm, s=1.2, lw=0, zorder=3,
                        rasterized=True)
        _edge(ax)
        if k == 0:
            ax.tricontour(JJ["y"], JJ["x"], JJ["g"], levels=[0.0], colors="k", linewidths=0.6, zorder=4)
            ax.set_title(f"(a) start: overlap inside $g=0$,\n{pc((JJ['g'] < 0).mean())} of the joint points",
                         fontsize=7.5)
        else:
            hot = JJ["g"] < CONTACT
            ax.scatter(JJ["y"][hot], JJ["x"][hot], s=4, facecolors="none", edgecolors="k", lw=0.4, zorder=4)
            ax.set_title(f"(b) assembled: contact circled;\nmedian gap {m(JJ['g'].median())} mm", fontsize=7.5)
        _face_labels(ax, JJ)
        _zoom(ax, JJ, pad=40)
        _plan(ax, ylabel=k == 0)
    _cbar(fig, sc, axs, r"gap at the joint points [mm]", shrink=0.85, pad=0.02)
    fig.suptitle(f"Largest motion: {pair(r['A'], r['B'])}, $B$ {QNAME[r['q']]} of $A$, $|\\bm{{d}}| = "
                 f"{r['d']:.2f}$ mm and {m(r['rot_deg'])}" + r"$^\circ$" + f"; {r['how']}", y=1.02)
    return fig


# ===================================================================
# Fig. 10 -- which module
# ===================================================================

@timed
def fig_modules(series=SERIES):
    """Per module, over all joints it takes part in: seating motion, contact and gap after resting."""
    T = verdicts(series)
    names = sorted(set(T["A"]) | set(T["B"]))
    rows = []
    for n in names:
        Tn = T[(T["A"] == n) | (T["B"] == n)]
        rows.append(dict(m=short(n), d=Tn["d"].mean(), contact=100 * Tn["contact"].mean(), g=Tn["g_med"].mean()))
    M = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 3, figsize=(W, 0.3 * W))
    for k, (ax, col, lab, c) in enumerate(((axs[0], "d", r"mean $|\bm{d}|$ [mm]", BLUE),
                                           (axs[1], "contact", r"mean contact [\%]", RED),
                                           (axs[2], "g", r"mean median gap [mm]", GREY))):
        ax.bar(M["m"], M[col], color=c, width=0.7)
        ax.axhline(M[col].mean(), color="k", lw=0.6, ls="--")
        i = M[col].idxmax()
        ax.set_title(f"({'abc'[k]}) highest {M['m'][i]}: {m(M[col][i])}, mean {m(M[col].mean())}", fontsize=7.5)
        ax.set_ylabel(lab); ax.tick_params(axis="x", labelsize=6, rotation=90)
    i = M["d"].idxmax()
    fig.suptitle(f"Module {M['m'][i]} moves most when seated (mean {m(M['d'][i])} mm against {m(M['d'].mean())} mm "
                 f"for the series)", y=1.02)
    fig.tight_layout()
    return fig


# ===================================================================
# sections and examples
# ===================================================================

def example(kind="typical", series=SERIES):
    """(A, B, q) of a joint to look at: 'typical' (median motion and gap), 'largest' (largest motion), 'walls'
    (contact at steep faces only), 'faces' (contact at flat faces, most contact pairs)."""
    V = verdicts(series)
    if kind == "largest":
        r = V.loc[V["d"].idxmax()]
    elif kind == "walls":
        Wd = V[V["how"] == "walls"]
        r = (Wd if len(Wd) else V).sort_values("contact_walls").iloc[len(Wd) // 2 if len(Wd) else 0]
    elif kind == "faces":
        Wd = V[V["how"].isin(["faces and walls", "faces"])]
        r = (Wd if len(Wd) else V).sort_values("contact_faces").iloc[-1]
    else:
        s_ = ((V["d"] - V["d"].median()).abs() / V["d"].std() + (V["g_med"] - V["g_med"].median()).abs() / V["g_med"].std())
        r = V.loc[s_.idxmin()]
    return r["A"], r["B"], r["q"]


@timed
def fig_section(a, b, q, state="assembled"):
    """Two vertical sections x = const through one joint, one through each face (B on A, B under A), each
    through the largest contact zone of that face or, without contact, through its smallest gap. Top: the two
    scans to scale with the joint points. Bottom: along the section, the top of the lower facet and the bottom
    of the upper facet relative to the design, the gap between them shaded, contact circled."""
    import trimesh
    from matplotlib.collections import LineCollection
    J, T, _ = joint_state(a, b, q, state)
    ma = sp.get_aligned_mesh(a)
    mb = sp.get_aligned_mesh(b)
    mb.apply_transform(T)
    xs = np.unique(J["x"])
    fig, axs = plt.subplots(2, 2, figsize=(W, 0.62 * W), gridspec_kw=dict(height_ratios=[1, 1.15]))
    for col, (face, c, lab) in enumerate((("bearing", RED, r"$B$ lies on $A$"), ("under", BLUE, r"$B$ lies under $A$"))):
        F = J[J["face"] == face]
        z = sa.contact_zones(F)
        if z.max() > 0:
            x = F["x"].to_numpy()[z == np.bincount(z[z > 0]).argmax()].mean()
        else:
            x = F["x"].to_numpy()[F["g"].to_numpy().argmin()]
        x = xs[np.abs(xs - x).argmin()]
        R = F[np.abs(F["x"] - x) < 1e-6].sort_values("y")
        con = R[R["g"] < CONTACT]
        ax = axs[0, col]
        for mesh, cc, ml in ((ma, BROWN, f"$A$ = {short(a)}"), (mb, DGREEN, f"$B$ = {short(b)}")):
            seg = trimesh.intersections.mesh_plane(mesh, plane_normal=[1, 0, 0], plane_origin=[x, 0, 0])
            ax.add_collection(LineCollection(seg[:, :, [1, 2]], colors=cc, lw=0.6, label=ml))
        ax.scatter(R["y"], R["z"], s=1.5, color=c, lw=0, zorder=3)
        ax.scatter(con["y"], con["z"], s=10, facecolors="none", edgecolors="k", lw=0.5, zorder=4, label="contact")
        ax.set_xlim(R["y"].min() - 40, R["y"].max() + 40)
        ax.set_aspect("equal"); ax.autoscale(axis="y"); ax.set_xlabel(r"$y$ [mm]"); ax.set_ylabel(r"$z$ [mm]")
        ax.legend(loc="best", fontsize=6, handlelength=1.2)
        ax.set_title(f"({'ab'[col]}) where {lab}: section $x = {x:.0f}$ mm, to scale", fontsize=7.5)
        ax = axs[1, col]
        lo_c, up_c = (BROWN, DGREEN) if face == "bearing" else (DGREEN, BROWN)
        brk = np.flatnonzero(np.diff(R["y"].to_numpy()) > 1.5 * sa.GRID) + 1
        for part in np.split(np.arange(len(R)), brk):
            P = R.iloc[part]
            lo, up = P["z"] - P["z0_lo"], P["z_up"] - P["z0_lo"]
            ax.plot(P["y"], lo, color=lo_c, lw=0.9)
            ax.plot(P["y"], up, color=up_c, lw=0.9)
            ax.fill_between(P["y"], lo, up, color=c, alpha=0.18, lw=0)
        ax.scatter(con["y"], con["z"] - con["z0_lo"], s=10, facecolors="none", edgecolors="k", lw=0.5, zorder=4)
        ax.axhline(0, color="k", lw=0.4, ls=":")
        ax.set_xlim(axs[0, col].get_xlim()); ax.set_xlabel(r"$y$ [mm]")
        ax.set_ylabel(r"$z - z^{0}_{\mathrm{lo}}$ [mm]")
        lower, upper = ("A", "B") if face == "bearing" else ("B", "A")
        ax.text(0.02, 0.97, f"lower line: top of ${lower}$, upper line: bottom of ${upper}$\n"
                f"gap: median {m(R['g'].median())}, min {m(R['g'].min())} mm; contact at {len(con)} of {len(R)} points",
                transform=ax.transAxes, va="top", fontsize=6.3,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.4))
        ax.set_title(f"({'cd'[col]}) magnified along $z$; median gap of the face {m(F['g'].median())} mm", fontsize=7.5)
    what = WHAT[state]
    fig.suptitle(f"{pair(a, b)}, $B$ {QNAME[q]} of $A$, {what}: median gap {m(J['g'].median())} mm over the joint, "
                 f"contact at {int((J['g'] < CONTACT).sum())} points", y=1.0)
    fig.tight_layout()
    return fig


# ===================================================================
# 3-D views (k3d, typeset by KaTeX)
# ===================================================================

DISPLAY_CELL = 6.0       # vertex clustering of the meshes in the 3-D view only [mm] (keeps the notebook small)


def _display(vertices, faces, cell=DISPLAY_CELL):
    """Display copy of a mesh: vertices merged on a cell grid, degenerate and repeated faces dropped."""
    v = np.asarray(vertices, float)
    key = np.floor(v / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    vn = np.zeros((inv.max() + 1, 3))
    np.add.at(vn, inv, v)
    vn /= np.bincount(inv)[:, None]
    f = inv[np.asarray(faces)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    return np.array(vn, np.float32), np.array(f[np.sort(first)], np.uint32)


def _k3d_gmap(vmin, vmax):
    """coolwarm_r for k3d with white at g = 0 (TwoSlopeNorm)."""
    cw, p0 = plt.get_cmap("coolwarm_r"), -vmin / (vmax - vmin)
    cmap = []
    for s in np.linspace(0.0, 1.0, 65):
        r, gg, bb, _ = cw(0.5 * s / p0 if s <= p0 else 0.5 + 0.5 * (s - p0) / (1.0 - p0))
        cmap.extend([float(s), float(r), float(gg), float(bb)])
    return cmap


def _k3d_joint_layers(plot, J, q, vmin, vmax, cmap, contact_size=9.0):
    """Joint points coloured by the gap and the contact points in black."""
    import k3d
    pts = k3d.points(np.ascontiguousarray(J[["x", "y", "z"]].to_numpy(np.float32)),
                     attribute=np.ascontiguousarray(J["g"].to_numpy(np.float32)),
                     color_map=cmap, color_range=[vmin, vmax], point_size=3.0, shader="flat", name=f"gap q = {q}")
    plot += pts
    c = J[J["g"] < CONTACT]
    if len(c):
        plot += k3d.points(np.ascontiguousarray(c[["x", "y", "z"]].to_numpy(np.float32)), color=0x000000,
                           point_size=contact_size, shader="3d", name=f"contact q = {q}")
    return pts


def k3d_view(name_a, state="assembled", neighbors=None, height=640):
    """A (beige) and its four neighbours (green) in 3-D, at the start or assembled; joint points coloured by the gap
    (white contact, blue open), contact points as black dots."""
    import k3d
    import scan_plots as spl
    t0 = time.time()
    nb = neighbors or _neighbors(name_a)
    data = {q: joint_state(name_a, b, q, state) for q, b in nb.items()}
    g = np.concatenate([J["g"] for J, _, _ in data.values()])
    vmin, vmax = min(float(g.min()), -0.1), max(float(g.max()), 0.1)
    cmap = _k3d_gmap(vmin, vmax)
    plot = k3d.plot(grid_visible=False, height=height, camera_auto_fit=True)
    mesh = sp.get_aligned_mesh(name_a)
    plot += k3d.mesh(*_display(mesh.vertices, mesh.faces), color=0xe6e2db, side="double", name=f"A: {short(name_a)}")
    for q, b in nb.items():
        mb = sp.get_aligned_mesh(b)
        mb.apply_transform(data[q][1])
        plot += k3d.mesh(*_display(mb.vertices, mb.faces), color=0xd7ebd6, opacity=0.85, side="double",
                         name=f"B {q}: {short(b)}")
    pts = None
    for q, (J, _, P) in data.items():
        pts = _k3d_joint_layers(plot, J, q, vmin, vmax, cmap, contact_size=0.0 if state == "start" else 9.0)
        if P is not None:
            _k3d_contacts(plot, P, q)
    plot.colorbar_object_id = pts.id
    what = {"start": "start (design position)", "assembled": "assembled without overlap"}[state]
    plot += k3d.text2d(_k3d_tex(f"{what}: A = {short(name_a)}, neighbours " + ", ".join(short(b) for b in nb.values())
                                + f"; gap from {vmin:.1f} to {vmax:.1f} mm, contact (black) "
                                f"{100 * (g < CONTACT).mean():.1f} % of the points; {hms(time.time() - t0)}"),
                       position=(0.02, 0.02), reference_point="lt", color=0x000000, size=0.9, label_box=True,
                       name="title")
    return spl.add_k3d_axes(plot)


def _k3d_contacts(plot, P, q):
    """The contact pairs of the fine ray grid (flat and steep faces) as black dots."""
    import k3d
    c = P[(P["gn"] < CONTACT) & ~P["isolated"]]
    if len(c):
        plot += k3d.points(np.ascontiguousarray(c[["px", "py", "pz"]].to_numpy(np.float32)), color=0x000000,
                           point_size=4.0, shader="3d", name=f"contact (flat, steep faces) q = {q}")


def k3d_joint(a, b, q, state="assembled", height=560):
    """Close-up of one joint in 3-D: A and B, the joint points coloured by the gap, contact in black."""
    import k3d
    J, T, P = joint_state(a, b, q, state)
    vmin, vmax = min(float(J["g"].min()), -0.1), max(float(J["g"].max()), 0.1)
    plot = k3d.plot(grid_visible=False, height=height, camera_auto_fit=True)
    mesh = sp.get_aligned_mesh(a)
    plot += k3d.mesh(*_display(mesh.vertices, mesh.faces), color=0xe6e2db, side="double", name=f"A: {short(a)}")
    mb = sp.get_aligned_mesh(b)
    mb.apply_transform(T)
    plot += k3d.mesh(*_display(mb.vertices, mb.faces), color=0xd7ebd6, opacity=0.6, side="double",
                     name=f"B: {short(b)}")
    pts = _k3d_joint_layers(plot, J, q, vmin, vmax, _k3d_gmap(vmin, vmax), 10.0)
    if P is not None:
        _k3d_contacts(plot, P, q)
    plot.colorbar_object_id = pts.id
    z = sa.contact_zones(J)
    plot += k3d.text2d(_k3d_tex(f"{short(a)}-{short(b)}, B {QNAME[q]} of A, {state}: contact (black) at "
                                f"{int((z > 0).sum())} points in {z.max()} zones; gap median {J['g'].median():.2f} mm, "
                                f"from {J['g'].min():.2f} to {J['g'].max():.2f} mm"),
                       position=(0.02, 0.02), reference_point="lt", color=0x000000, size=0.9, label_box=True,
                       name="title")
    return plot


# ===================================================================
# appendix tables
# ===================================================================

def definitions():
    rows = [
        ("A, B", "module below-left in the index order (A) and its diagonal neighbour (B), both scans"),
        ("q, t_q", "position of B: t_q = (+-t_x, +-t_y, 0), upper/lower right/left of A in plan; only the start"),
        ("ray, e", f"line along x, y or z through the region where A and B meet; coarse {sa.RAYS[0]}, fine "
                     f"{sa.RAYS[1]} mm (vertical, horizontal spacing)"),
        ("interval", "material of a scan on a ray, entry to exit; counted where it covers half an interval of S_0"),
        ("g, g_n", "separation of an interval of A and one of B along the ray e, normal to the face of B; < 0 = overlap"),
        ("u", "displacement of a point p of B: u = d + omega x (p - c)"),
        ("n_B", "outward unit normal of the face of B that bounds a pair; |n_B.e| >= 1/2 required"),
        ("d, omega, ell", f"translation, small rotation of B; lever arm {sa.ROT_ARM:.0f} mm"),
        ("assembled", f"B after the smallest motion with no pair overlapping by more than {sa.TOL} mm (sa.fit)"),
        ("joint point", f"vertical ray of the {sa.GRID:.0f} mm plan grid where a facet of A and a facet of B lie on "
                        "each other in S_0"),
        ("J+, J-", "joint points where B lies on A, where B lies under A"),
        ("g0", "design gap of a joint point, bottom of the upper facet minus top of the lower facet in S_0"),
        ("spike", f"isolated joint point {sa.SPIKE} mm below the median gap of its neighbours, excluded"),
        ("contact", f"pair with g_n < g_c = {CONTACT} mm; at flat faces (|n_B,z| >= 0.7) or steep faces (slits, creases)"),
        ("contact zone", f"contact joint points closer than {sa.ZONE:.0f} mm in plan"),
        ("play", "smallest gap in J-: how far B could lift"),
    ]
    return pd.DataFrame(rows, columns=["symbol", "meaning"]).style.hide(axis="index") \
        .set_properties(**{"text-align": "left"})


def timing():
    return pd.DataFrame([(k, hms(v)) for k, v in TIMES.items()], columns=["figure / table", "run time"]) \
        .style.hide(axis="index")
