"""All plots for the WB2-LC3 scan comparison -- NO computation here.

Computation (cached pipeline, tables, numeric checks) lives in
`scan_pipeline.py`; this module only draws. Conventions fixed for this
campaign:
- every multi-module figure uses ONE shared colour scale (true pooled
  extremes, endpoints labelled), so the four replicates read on one scale;
- static figures are TOP VIEWS; the notebook shows ONE interactive k3d
  plot, the surface change of one E specimen between demoulding and
  day 8 (k3d_epoch_change). The per-scan k3d_* functions stay for
  inspection by hand, never one notebook cell per scan (that made the
  notebook slow);
- all scatter plots pass rasterized=True (vector export of the full point
  sets is what made the notebook slow, never remove it);
- figures land in Output/ (png+svg+pdf); the paper figures are ALSO
  copied to Output/paper_figures/ (PAPER_FIG_DIR; the paper itself is not in this repository);
- every figure takes a scan set (`modules`: None = sp.MODULES, a group name
  "M"/"E"/"EK", or a list). Only the paper set M1-M4 reaches the paper
  folder; any other set is saved to Output/ with the set name appended
  (thickness_topview_E.png), so further scans never change a paper figure.
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import trimesh
import k3d

import scan_pipeline as sp

# public repository: the paper is not here, its figures go to Output/paper_figures
PAPER_FIG_DIR = os.path.join(sp.OUT, "paper_figures")
rcParams["font.family"] = "Times New Roman"
rcParams["mathtext.fontset"] = "stix"
rcParams["axes.spines.top"] = False
rcParams["axes.spines.right"] = False
rcParams["image.cmap"] = "coolwarm"          # every map in the scan comparison is coolwarm


# ===================================================================
# shared helpers
# ===================================================================

def _href():
    """Mathtext name of the thickness reference: the cast module (sp.CAST) or the plain design."""
    return r"h_{\mathrm{cast}}" if sp.CAST else r"h_{\mathrm{analytical}}"


def _save(fig, stem, paper=False, modules=None):
    tag = sp.set_tag(modules)
    stem, paper = stem + tag, paper and not tag
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(sp.OUT, f"{stem}.{ext}"), dpi=200, bbox_inches="tight")
    if paper:
        os.makedirs(PAPER_FIG_DIR, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(PAPER_FIG_DIR, f"{stem}.{ext}"), dpi=200,
                        bbox_inches="tight")


def _cbar(fig, sm, axs, label, vmin, vmax, fmt="{:.1f}", step=None):
    # ONE colorbar for a whole row/figure; endpoint ticks ARE the true
    # pooled data extremes -- never let the locator hide them.  With ``step``
    # the range is already rounded out to whole steps (_round_out) and the
    # ticks are the round values from vmin to vmax.
    cb = fig.colorbar(sm, ax=axs, shrink=0.85)
    ticks = np.arange(vmin, vmax + 1e-9, step) if step else np.linspace(vmin, vmax, 5)
    cb.set_ticks(ticks); cb.set_ticklabels(["0" if abs(t) < 1e-9 else fmt.format(t) for t in ticks])
    cb.ax.tick_params(labelsize=10)
    cb.set_label(label, fontsize=12)
    return cb


def _draw_outline(ax):
    for poly in sp.faces_nom:
        pv = sp.X_nom[list(poly) + [poly[0]]]
        ax.plot(pv[:, 0], pv[:, 1], color="0.75", lw=0.4, zorder=1)
    ax.set_aspect("equal"); ax.tick_params(labelsize=10)


def _round_out(lo, hi, step=5.0):
    """The data range widened to whole multiples of ``step``: the scale still
    reaches both extremes and its ticks are round numbers (0, 5, 10 mm, ...)."""
    return step * np.floor(float(lo) / step), step * np.ceil(float(hi) / step)


def _pooled_range(key_fn, modules=None):
    vals = [np.asarray(key_fn(sp._r(name))) for name in sp.resolve(modules)]
    return (min(v.min() for v in vals), max(v.max() for v in vals))


def _pooled_sym(key_fn, modules=None):
    """Range of a signed field: the true pooled minimum and maximum (the colour
    scale reaches both); zero stays on the neutral centre through _div_norm."""
    return _pooled_range(key_fn, modules)


def _peers(name, modules=None):
    """The scan set whose pooled scale a single-scan plot uses: `modules`
    when given, else MODULES when the scan is in it, else the scan's group."""
    if modules is not None:
        return sp.resolve(modules)
    if name in sp.MODULES:
        return list(sp.MODULES)
    return list(sp.GROUPS.get(sp.SCAN_REGISTRY.get(name, {}).get("group"), [name]))


def _shared_text(mods):
    return "M1-M4" if mods == sp.PAPER_MODULES else ", ".join(sp.label(m) for m in mods)


def _div_norm(lo, hi):
    """Norm for a signed field on coolwarm: ends at the data extremes, centre at zero."""
    from matplotlib.colors import TwoSlopeNorm
    return TwoSlopeNorm(vmin=min(float(lo), -1e-6), vcenter=0.0, vmax=max(float(hi), 1e-6))


def _mpl_to_k3d_colormap(cmap_name, n=32):
    cmap = plt.get_cmap(cmap_name)
    out = []
    for s in np.linspace(0, 1, n):
        r, g, b, _ = cmap(s)
        out.extend([float(s), float(r), float(g), float(b)])
    return out


def add_k3d_axes(plot, length=150.0, origin=(0.0, 0.0, 0.0), label_prefix="",
                 colors=(0xff0000, 0x00aa00, 0x2255ff)):
    o = np.array(origin, dtype=np.float32)
    for vec, color, label in (((length, 0, 0), colors[0], "x"),
                              ((0, length, 0), colors[1], "y"),
                              ((0, 0, length), colors[2], "z")):
        end = o + np.array(vec, dtype=np.float32)
        plot += k3d.line(np.array([o, end]), color=color, width=1.5,
                         name=f"{label_prefix}axis {label}")
        plot += k3d.text(f"{label_prefix}{label}", position=end.tolist(), color=color,
                         size=1.0, name=f"{label_prefix}axis {label} label")
    return plot


def _k3d_heatmap(points, values, vmin, vmax, cmap_name, scale_label, title,
                 height=512, point_size=10.0, shared="M1-M4"):
    # Colours the actual measurement POINTS (not a smoothed surface), with
    # the nominal geometry as a faint solid backdrop. The colour range is
    # the THEME's pooled range across all four modules, so consecutive
    # module cells read on one scale; the bounds are printed as well.
    print(f"color scale ({scale_label}): [{vmin:.3f}, {vmax:.3f}] "
          f"(shared across {shared})")
    pts_obj = k3d.points(points.astype(np.float32), attribute=values.astype(np.float32),
                         color_map=_mpl_to_k3d_colormap(cmap_name),
                         color_range=[float(vmin), float(vmax)],
                         point_size=point_size, shader="3dSpecular",
                         name="measurement (heatmap)")
    plot = k3d.plot(grid_visible=True, colorbar_object_id=pts_obj.id, height=height)
    plot += pts_obj
    plot += k3d.mesh(sp.X_nom.astype(np.float32), sp.nominal_mesh.faces.astype(np.uint32),
                     color=0x333333, opacity=0.10, flat_shading=True, side="double",
                     name="TMSEB nominal (reference)")
    plot += k3d.text2d(title, position=(0.02, 0.02), reference_point="lt",
                       color=0x000000, size=1.1, label_box=True, name="title")
    plot += k3d.text2d(f"max = {vmax:.2f}", position=(0.99, 0.04), reference_point="rt",
                       color=0x000000, size=0.9, label_box=True, name="scale max")
    plot += k3d.text2d(f"min = {vmin:.2f}", position=(0.99, 0.11), reference_point="rt",
                       color=0x000000, size=0.9, label_box=True, name="scale min")
    return add_k3d_axes(plot)


# ===================================================================
# alignment
# ===================================================================

def _section_segments(mesh, axis, station):
    """Plane <axis>=station cut as raw (n,2,3) line segments -- robust on
    STL triangle soup, where Path3D.discrete can come back empty."""
    normal = np.zeros(3); normal[axis] = 1.0
    origin = np.zeros(3); origin[axis] = station
    seg = trimesh.intersections.mesh_plane(mesh, plane_normal=normal,
                                           plane_origin=origin)
    if len(seg) == 0:
        return np.zeros((0, 2, 2))
    other = 1 - axis  # axis 0 (x=const) -> plot y; axis 1 (y=const) -> plot x
    return np.stack([seg[:, :, other], seg[:, :, 2]], axis=-1)


SECTION_STATIONS = [-300, -200, -100, 0, 100, 200, 300]
SECTION_MARKS = [-250, -170, -135, -60, 0, 60, 135, 170, 250]


def _x_crossings(segs, x0):
    zs = []
    for (p, q) in segs:
        (x1, z1), (x2, z2) = p, q
        if (x1 - x0) * (x2 - x0) <= 0 and abs(x2 - x1) > 1e-12:
            t = (x0 - x1) / (x2 - x1)
            zs.append(z1 + t * (z2 - z1))
    return np.sort(np.asarray(zs))


def _across_wall(segs, x0):
    """Vertical extent at x0 and the across-wall thickness =
    vertical extent x cos(local trace slope)."""
    zs = _x_crossings(segs, x0)
    if len(zs) < 2:
        return None
    v = zs[-1] - zs[0]
    za, zb = _x_crossings(segs, x0 - 4), _x_crossings(segs, x0 + 4)
    slope = (zb[-1] - za[-1]) / 8.0 if len(za) and len(zb) else 0.0
    return v * np.cos(np.arctan(abs(slope)))


def _cut_locator(ax, y0):
    """Top view of the module with the cutting line at y0."""
    _draw_outline(ax)
    ax.axhline(y0, color="#00549f", lw=1.0)
    ax.text(0, y0 + 18, f"cut y={y0:+.0f}", color="#00549f", fontsize=10,
            ha="center")
    ax.set_xlim(-300, 300); ax.set_ylim(-440, 440)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot_cut_faces(name, stations=None, marks=None):
    """Cut faces (section planes normal to y) for one module. Left of
    each face: a top-view locator showing WHERE the cut line sits on
    the module. Right: analytical geometry (black) vs aligned raw scan
    (red dashed); numbers at the marked x positions are the ACROSS-WALL
    thickness across the wall -- scan in bold red, design in black.

    `stations` is the list of y positions to cut at, e.g.
    [-200, -100, 0, 100, 200]; default SECTION_STATIONS. `marks` is
    the list of x positions where the across-wall thickness is
    measured on every cut; default SECTION_MARKS."""
    mesh = sp.get_aligned_mesh(name)
    stations = SECTION_STATIONS if stations is None else list(stations)
    marks = SECTION_MARKS if marks is None else list(marks)
    n = len(stations)
    fig = plt.figure(figsize=(15, 3.2 * n))
    gs = fig.add_gridspec(n, 2, width_ratios=[0.45, 3.2], wspace=0.16,
                          hspace=0.30)
    for k, y0 in enumerate(sorted(stations, reverse=True)):
        axl = fig.add_subplot(gs[k, 0])
        _cut_locator(axl, y0)
        axl.set_anchor("E")
        ax = fig.add_subplot(gs[k, 1])
        ax.set_anchor("W")
        seg_nom = _section_segments(sp.nominal_mesh, 1, y0)
        seg_scan = _section_segments(mesh, 1, y0)
        ax.add_collection(LineCollection(seg_nom, colors="k", lw=0.6, zorder=2))
        ax.add_collection(LineCollection(seg_scan, colors="#cc071e", lw=0.6,
                                         linestyle="--", zorder=3))
        for x0 in marks:
            sv = _across_wall(seg_scan, x0)
            dv = _across_wall(seg_nom, x0)
            if sv is None or dv is None:
                continue
            ax.axvline(x0, color="#00549f", lw=0.4, alpha=0.3)
            # dimension arrows across the scan wall at x0: full
            # (filled) heads; where the wall is too thin for inward
            # heads, an inverted outside-to-inside pair is used instead
            zs = _x_crossings(seg_scan, x0)
            za, zb = _x_crossings(seg_scan, x0 - 6), _x_crossings(seg_scan, x0 + 6)
            if len(za) >= 2 and len(zb) >= 2:
                m_top = (zb[-1] - za[-1]) / 12.0
                m_bot = (zb[0] - za[0]) / 12.0
                # perpendicular to the wall: average of the two face
                # slopes; at a kink/composite column square to the top face
                if abs(np.degrees(np.arctan(m_top) - np.arctan(m_bot))) > 25:
                    slope = m_top
                else:
                    slope = 0.5 * (m_top + m_bot)
            else:
                slope = 0.0
            beta = np.arctan(slope)
            mid = np.array([x0, 0.5 * (zs[0] + zs[-1])])
            u = np.array([-np.sin(beta), np.cos(beta)])
            p1, p2 = mid - 0.5 * sv * u, mid + 0.5 * sv * u
            if sv >= 12.0:
                ax.annotate("", xy=tuple(p2), xytext=tuple(p1),
                            arrowprops=dict(arrowstyle="<|-|>",
                                            mutation_scale=7,
                                            color="k", lw=0.6,
                                            shrinkA=0, shrinkB=0))
            else:
                L = 9.0
                for tip, tail in ((p2, p2 + L * u), (p1, p1 - L * u)):
                    ax.annotate("", xy=tuple(tip), xytext=tuple(tail),
                                arrowprops=dict(arrowstyle="-|>",
                                                mutation_scale=7,
                                                color="k", lw=0.6,
                                                shrinkA=0, shrinkB=0))
            row2 = abs(x0) == 170
            ax.text(x0, -34 if row2 else -14, f"{sv:.1f}", color="#cc071e",
                    fontsize=9, ha="center", fontweight="bold")
            ax.text(x0, 111 if row2 else 101, f"{dv:.1f}", color="k",
                    fontsize=8, ha="center")
        ax.set_xlim(-295, 295); ax.set_ylim(-48, 124)
        ax.set_aspect("equal")
        ax.set_ylabel("height [mm]", fontsize=9)
        ax.set_xlabel("position [mm]", fontsize=8, labelpad=1)
        ax.tick_params(labelsize=8)
        # coordinate cross: arrows carry the axis letters x and z
        o = np.array([-288.0, -46.0])
        for tip, lbl, dx, dy in ((o + [30, 0], "$x$", 7, 0),
                                 (o + [0, 30], "$z$", 0, 7)):
            ax.annotate("", xy=tuple(tip), xytext=tuple(o),
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=8,
                                        color="k", lw=0.9))
            ax.text(tip[0] + dx, tip[1] + dy, lbl, fontsize=10, ha="center",
                    va="center")
        if k == 0:
            ax.set_title(f"{sp.label(name)} -- cross-sections: analytical "
                         f"(black) vs scan (red dashed)\n"
                         f"values = across-wall thickness $t$ in mm (not the "
                         f"vertical $h$): BLACK = analytical $t$, RED = $t$ "
                         f"measured by the 3D scan; arrows span the measured "
                         f"wall", fontsize=11)

    _save(fig, f"cut_faces_{name}", paper=name in sp.PAPER_MODULES, modules=sp.PAPER_MODULES)
    plt.show()


def k3d_alignment(name):
    """Aligned raw scan mesh (grey solid) with the analytical geometry
    (red, semi-transparent) in the same frame -- rotate to inspect."""
    mesh = sp.get_aligned_mesh(name)
    plot = k3d.plot(grid_visible=True, height=512)
    plot += k3d.mesh(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32),
                     color=0x999999, opacity=1.0, flat_shading=True, side="double",
                     name=f"{sp.label(name)} aligned raw scan")
    plot += k3d.mesh(sp.X_nom.astype(np.float32), sp.nominal_mesh.faces.astype(np.uint32),
                     color=0xcc071e, opacity=0.45, flat_shading=True, side="double",
                     name="analytical geometry")
    plot += k3d.text2d(f"{sp.label(name)}  (ICP RMS {sp._r(name)['icp_rms']:.2f} mm)",
                       position=(0.02, 0.02), reference_point="lt", color=0x000000,
                       size=1.1, label_box=True, name="title")
    return add_k3d_axes(plot)


def k3d_nominal():
    plot = k3d.plot(grid_visible=True)
    plot += k3d.mesh(sp.nominal_mesh.vertices.astype(np.float32),
                     sp.nominal_mesh.faces.astype(np.uint32),
                     color=0x6699cc, opacity=1.0, flat_shading=True, side="double",
                     name="TMSEB nominal (solid)")
    return add_k3d_axes(plot)


def k3d_reconstructed(name):
    r = sp._r(name)
    plot = k3d.plot(grid_visible=True, height=512)
    plot += k3d.mesh(r["X2"].astype(np.float32), r["m2_faces_tri"].astype(np.uint32),
                     color=0x88aa66, opacity=1.0, flat_shading=True, side="double",
                     name=f"{name} reconstructed (solid)")
    plot += k3d.text2d(name, position=(0.02, 0.02), reference_point="lt",
                       color=0x000000, size=1.1, label_box=True, name="title")
    return add_k3d_axes(plot)


# ===================================================================
# theme "h" -- z-direction thickness on the RAW aligned scans
# ===================================================================

def topview_h(zero_band=0.5, modules=None):
    """2x4 top view: h_scan (coolwarm, measured on the full-res raw
    scans) and the difference h_scan - h_analytical -- the
    mould-deformation field -- on a diverging blue-white-red scale
    centred at zero. Points with |difference| <= zero_band (mm) are
    drawn WHITE, so zero-error regions read directly as white; the
    band is a free input. h_analytical (the SAME vertical-ray
    extraction on the configured analytical solid, paired per column)
    is not plotted, being constant at h on ~99% of columns; it enters
    through the difference row. One shared pooled scale per row, rounded
    out to whole 5 mm steps so the ticks are round values (0, 5, 10 mm).
    The h_scan scale is the one the scan explorer and the section GIF use.
    Also the paper figure (thickness_topview). `modules` = the scan set,
    one column per scan."""
    from matplotlib.colors import TwoSlopeNorm
    mods = sp.resolve(modules)
    lo1, hi1 = _round_out(*_pooled_range(lambda r: r["hz_raw_values"], mods))
    devs = {}
    for n in mods:
        devs[n] = sp.dh_field(sp._r(n))
    d_lo, d_hi = _round_out(min(d.min() for _, d in devs.values()),
                            max(d.max() for _, d in devs.values()))
    norm = TwoSlopeNorm(vmin=min(d_lo, -1e-6), vcenter=0.0, vmax=d_hi)
    fig, axes = plt.subplots(2, len(mods), figsize=(3.9 * len(mods), 9), squeeze=False,
                             constrained_layout=True)
    for j, name in enumerate(mods):
        r = sp._r(name)
        pts, hs = r["hz_raw_points"], r["hz_raw_values"]
        for ax in axes[:, j]:
            _draw_outline(ax)
        axes[1, j].set_xlabel("x (mm)", fontsize=12)
        if j == 0:
            for ax in axes[:, j]:
                ax.set_ylabel("y (mm)", fontsize=12)
        sm1 = axes[0, j].scatter(pts[:, 0], pts[:, 1], c=hs, cmap="coolwarm",
                                 vmin=lo1, vmax=hi1, s=7, rasterized=True, zorder=2)
        axes[0, j].set_title(f"{sp.label(name)}  $h_{{\\mathrm{{scan}}}}$: mean {hs.mean():.1f} mm",
                             fontsize=12)
        p, d = devs[name]
        zero = np.abs(d) <= zero_band
        axes[1, j].scatter(p[zero, 0], p[zero, 1], c="white",
                           s=7, rasterized=True, zorder=2)
        sm2 = axes[1, j].scatter(p[~zero, 0], p[~zero, 1], c=d[~zero],
                                 cmap="coolwarm", norm=norm,
                                 s=7, rasterized=True, zorder=3)
        axes[1, j].set_title(
            f"{sp.label(name)}  $h_{{\\mathrm{{scan}}}}-{_href()}$: "
            f"mean {d.mean():+.2f} mm", fontsize=12)
    _cbar(fig, sm1, list(axes[0, :]), "$h_{\\mathrm{scan}}$ (mm)", lo1, hi1, fmt="{:.0f}", step=5.0)
    _cbar(fig, sm2, list(axes[1, :]),
          rf"$h_{{\mathrm{{scan}}}}-{_href()}$ (mm), "
          rf"white $|\Delta|\leq{zero_band:g}$", d_lo, d_hi, fmt="{:+.0f}", step=5.0)
    _save(fig, "thickness_topview", paper=not sp.CAST, modules=mods)
    plt.show()

def k3d_h(name, modules=None):
    """h_scan point heatmap for one module (scale shared across its set)."""
    r = sp._r(name)
    mods = _peers(name, modules)
    vmin, vmax = _pooled_range(lambda rr: rr["hz_raw_values"], mods)
    dev = sp.dh_field(r)[1]
    print(f"{sp.label(name)}: h_scan mean {r['hz_raw_values'].mean():.2f} mm "
          f"(n={len(r['hz_raw_values'])}) | h_scan - h_analytical mean "
          f"{dev.mean():+.2f} mm (p95 {np.percentile(dev, 95):+.2f}, "
          f"max {dev.max():+.2f})")
    return _k3d_heatmap(r["hz_raw_points"], r["hz_raw_values"], vmin, vmax,
                        "coolwarm", "h_scan (mm)", sp.label(name), shared=_shared_text(mods))


# ===================================================================
# theme "t" -- normal-direction manufactured thickness
# ===================================================================

def k3d_t(name, modules=None):
    """Manufactured thickness t point heatmap (scale shared across its set)."""
    r = sp._r(name)
    mods = _peers(name, modules)
    vmin, vmax = _pooled_range(lambda rr: rr["thickness_values"], mods)
    print(f"{sp.label(name)}: t mean {r['stats_thickness']['mean_thickness']:.2f} mm, "
          f"material deviation mean {r['stats_thickness_material']['mean_signed_dev']:+.2f} mm, "
          f"n={len(r['thickness_values'])}")
    return _k3d_heatmap(r["thickness_points"], r["thickness_values"], vmin, vmax,
                        "coolwarm", "t (mm)", sp.label(name), shared=_shared_text(mods))


# ===================================================================
# theme "normals" -- facet-normal orientation deviation
# ===================================================================

def topview_normals(modules=None):
    """1x4 top view of the orientation deviation phi_scan - phi_nominal
    (coolwarm symmetric, one shared scale)."""
    mods = sp.resolve(modules)
    lo, hi = _pooled_sym(lambda r: r["thickness_orientation_dev"], mods)
    fig, axes = plt.subplots(1, len(mods), figsize=(3.9 * len(mods), 4.8), squeeze=False,
                             constrained_layout=True)
    axes = axes[0]
    for j, name in enumerate(mods):
        r = sp._r(name)
        ax = axes[j]
        _draw_outline(ax)
        sm = ax.scatter(r["thickness_points"][:, 0], r["thickness_points"][:, 1],
                        c=r["thickness_orientation_dev"], cmap="coolwarm",
                        norm=_div_norm(lo, hi), s=8, rasterized=True, zorder=2)
        ax.set_xlabel("x (mm)", fontsize=12)
        if j == 0:
            ax.set_ylabel("y (mm)", fontsize=12)
        ax.set_title(f"{sp.label(name)}  $\\Delta\\varphi$: mean "
                     f"{r['stats_orientation']['mean_deg']:+.2f}$^\\circ$", fontsize=12)
    _cbar(fig, sm, list(axes), r"$\varphi_{\mathrm{scan}}-\varphi_{\mathrm{nominal}}$ (deg)",
          lo, hi)
    _save(fig, "orientation_topview", modules=mods)
    plt.show()


def topview_deviation_panel(modules=None):
    """One 3x4 figure replacing the three separate 3-D heatmaps:
    (a) material thickness deviation, (b) orientation deviation,
    (c) Method-2 facet offsets. Top view, one shared scale per row."""
    mods = sp.resolve(modules)

    def _clip(fn):
        v = np.concatenate([np.asarray(fn(sp._r(n))).ravel() for n in mods])
        v = v[np.isfinite(v)]
        return float(v.min()), float(v.max())          # the scale reaches the extremes
    d_lo, d_hi = _clip(lambda r: r["thickness_material_dev"])
    o_lo, o_hi = _clip(lambda r: r["thickness_orientation_dev"])
    p_lo, p_hi = _clip(lambda r: np.asarray(r["placement_offsets"]))
    fig, axes = plt.subplots(3, len(mods), figsize=(3.9 * len(mods), 13.2), squeeze=False,
                             constrained_layout=True)
    for j, name in enumerate(mods):
        r = sp._r(name)
        pts = r["thickness_points"]
        for ax in axes[:, j]:
            _draw_outline(ax)
        sm1 = axes[0, j].scatter(pts[:, 0], pts[:, 1], c=r["thickness_material_dev"],
                                 cmap="coolwarm", norm=_div_norm(d_lo, d_hi), s=8,
                                 rasterized=True, zorder=2)
        axes[0, j].set_title(sp.label(name), fontsize=13)
        sm2 = axes[1, j].scatter(pts[:, 0], pts[:, 1], c=r["thickness_orientation_dev"],
                                 cmap="coolwarm", norm=_div_norm(o_lo, o_hi), s=8,
                                 rasterized=True, zorder=2)
        cen = np.asarray(r["placement_points"])[:, :2]
        off = np.asarray(r["placement_offsets"])
        sm3 = axes[2, j].scatter(cen[:, 0], cen[:, 1], c=off, cmap="coolwarm",
                                 norm=_div_norm(p_lo, p_hi), s=110, edgecolors="k",
                                 linewidths=0.4, zorder=3)
        axes[2, j].set_xlabel("x (mm)", fontsize=12)
        if j == 0:
            for i, lab in enumerate(("(a) $\\delta t$", "(b) $\\Delta\\varphi$",
                                     "(c) facet offset")):
                axes[i, 0].set_ylabel(f"{lab}\ny (mm)", fontsize=12)
    _cbar(fig, sm1, list(axes[0, :]), r"$\delta t$ (mm)", d_lo, d_hi)
    _cbar(fig, sm2, list(axes[1, :]), r"$\varphi_s-\varphi_0$ (deg)", o_lo, o_hi)
    _cbar(fig, sm3, list(axes[2, :]), r"facet offset $o_k$ (mm)", p_lo, p_hi)
    _save(fig, "deviation_panel", paper=True, modules=mods)
    plt.show()


def k3d_normals(name, modules=None):
    """Orientation deviation point heatmap (scale shared across its set)."""
    r = sp._r(name)
    mods = _peers(name, modules)
    vmin, vmax = _pooled_sym(lambda rr: rr["thickness_orientation_dev"], mods)
    so = r["stats_orientation"]
    print(f"{sp.label(name)}: orientation deviation mean {so['mean_deg']:+.2f} deg "
          f"(rms {so['rms_deg']:.2f}, p95 {so['p95_abs_deg']:.2f}), "
          f"azimuth-complete mean {r['stats_orientation_full']['mean_deg']:.2f} deg")
    return _k3d_heatmap(r["thickness_points"], r["thickness_orientation_dev"],
                        vmin, vmax, "coolwarm", "phi_scan - phi_nominal (deg)", sp.label(name),
                        shared=_shared_text(mods))


# ===================================================================
# surface deviation and positioning
# ===================================================================

def topview_positioning(modules=None):
    """1x4 top view of the thickness-corrected positioning field d_pos
    (coolwarm symmetric, one shared scale). Also the paper figure."""
    mods = sp.resolve(modules)
    lo, hi = _pooled_sym(lambda r: (lambda d, v: d[v])(*sp.dpos_field(r)), mods)
    fig, axes = plt.subplots(1, len(mods), figsize=(3.9 * len(mods), 4.8), squeeze=False,
                             constrained_layout=True)
    axes = axes[0]
    for j, name in enumerate(mods):
        r = sp._r(name)
        dp, valid = sp.dpos_field(r)
        pts = r["pos_points"][valid]
        ax = axes[j]
        _draw_outline(ax)
        sm = ax.scatter(pts[:, 0], pts[:, 1], c=dp[valid], cmap="coolwarm",
                        norm=_div_norm(lo, hi), s=8, rasterized=True, zorder=2)
        ax.set_xlabel("x (mm)", fontsize=12)
        if j == 0:
            ax.set_ylabel("y (mm)", fontsize=12)
        ax.set_title(f"{sp.label(name)}  $d_{{\\mathrm{{pos}}}}$: mean {dp[valid].mean():+.2f} mm",
                     fontsize=12)
    _cbar(fig, sm, list(axes), r"$d_{\mathrm{pos}}$ (mm)", lo, hi)
    _save(fig, "positioning_field", paper=not sp.CAST, modules=mods)
    plt.show()


def k3d_positioning(name, modules=None):
    """Thickness-corrected positioning field d_pos (scale shared across its set)."""
    r = sp._r(name)
    mods = _peers(name, modules)
    vmin, vmax = _pooled_sym(lambda rr: (lambda d, v: d[v])(*sp.dpos_field(rr)), mods)
    dp, valid = sp.dpos_field(r)
    print(f"{sp.label(name)}: d_pos mean {dp[valid].mean():+.2f} mm, "
          f"rms {np.sqrt((dp[valid]**2).mean()):.2f} mm, n={valid.sum()}")
    return _k3d_heatmap(r["pos_points"][valid], dp[valid], vmin, vmax,
                        "coolwarm", "d_pos (mm)", sp.label(name), shared=_shared_text(mods))


def plot_cut_faces_paper(modules=("M1", "M4"), stations=(-200, 0, 200),
                         marks=None):
    """Compact paper version of the cut faces: selected stations (rows)
    for selected modules (columns), analytical black vs scan red dashed,
    across-wall thickness t at the marks (scan bold red, design black),
    dimension arrows; the station locator marks each cutting line.
    `marks` is the list of x measurement positions; default
    SECTION_MARKS."""
    marks = SECTION_MARKS if marks is None else list(marks)
    fig, axes = plt.subplots(len(stations), len(modules),
                             figsize=(7.5 * len(modules), 2.9 * len(stations)),
                             squeeze=False)
    for j, name in enumerate(modules):
        mesh = sp.get_aligned_mesh(name)
        for i, y0 in enumerate(stations):
            ax = axes[i, j]
            seg_nom = _section_segments(sp.nominal_mesh, 1, y0)
            seg_scan = _section_segments(mesh, 1, y0)
            ax.add_collection(LineCollection(seg_nom, colors="k", lw=0.6, zorder=2))
            ax.add_collection(LineCollection(seg_scan, colors="#cc071e", lw=0.6,
                                             linestyle="--", zorder=3))
            for x0 in marks:
                sv = _across_wall(seg_scan, x0); dv = _across_wall(seg_nom, x0)
                if sv is None or dv is None:
                    continue
                zs = _x_crossings(seg_scan, x0)
                za, zb = _x_crossings(seg_scan, x0 - 6), _x_crossings(seg_scan, x0 + 6)
                if len(za) >= 2 and len(zb) >= 2:
                    m_top = (zb[-1] - za[-1]) / 12.0; m_bot = (zb[0] - za[0]) / 12.0
                    slope = m_top if abs(np.degrees(np.arctan(m_top) - np.arctan(m_bot))) > 25 \
                        else 0.5 * (m_top + m_bot)
                else:
                    slope = 0.0
                beta = np.arctan(slope)
                mid = np.array([x0, 0.5 * (zs[0] + zs[-1])])
                u = np.array([-np.sin(beta), np.cos(beta)])
                p1, p2 = mid - 0.5 * sv * u, mid + 0.5 * sv * u
                if sv >= 12.0:
                    ax.annotate("", xy=tuple(p2), xytext=tuple(p1),
                                arrowprops=dict(arrowstyle="<|-|>", mutation_scale=7,
                                                color="k", lw=0.6, shrinkA=0, shrinkB=0))
                else:
                    for tip, tail in ((p2, p2 + 9.0 * u), (p1, p1 - 9.0 * u)):
                        ax.annotate("", xy=tuple(tip), xytext=tuple(tail),
                                    arrowprops=dict(arrowstyle="-|>", mutation_scale=7,
                                                    color="k", lw=0.6, shrinkA=0, shrinkB=0))
                row2 = abs(x0) == 170
                ax.text(x0, -30 if row2 else -14, f"{sv:.1f}", color="#cc071e",
                        fontsize=9, ha="center", fontweight="bold")
                ax.text(x0, 111 if row2 else 101, f"{dv:.1f}", color="k", fontsize=8,
                        ha="center")
            ax.set_xlim(-295, 295); ax.set_ylim(-42, 124)
            ax.set_aspect("equal"); ax.tick_params(labelsize=8)
            ax.text(-288, 118, f"{sp.label(name)}, cut $y={y0:+d}$ mm", fontsize=10, va="top",
                    fontweight="bold")
            if i == len(stations) - 1:
                ax.set_xlabel("position [mm]", fontsize=9)
            if j == 0:
                ax.set_ylabel("height [mm]", fontsize=9)
    fig.tight_layout()
    in_paper = all(m in sp.PAPER_MODULES for m in modules)
    _save(fig, "cut_faces_paper", paper=in_paper,
          modules=sp.PAPER_MODULES if in_paper else list(modules))
    plt.show()


# ===================================================================
# summary figures
# ===================================================================

def plot_rms_by_method(modules=None):
    mods = sp.resolve(modules)
    df = sp.method_comparison_table(verbose=False, modules=mods)
    fig, ax = plt.subplots(figsize=(max(6, 0.75 * len(mods) + 3), 3.5))
    x = np.arange(len(mods)); width = 0.25
    ax.bar(x - width, df["rigid_rms"], width, label="rigid (nominal)", color="#8899aa")
    ax.bar(x, df["method1_rms"], width, label="Method 1 (parametric)", color="#00549f")
    ax.bar(x + width, df["method2_rms"], width, label="Method 2 (+ planar)", color="#d55e00")
    ax.set_xticks(x); ax.set_xticklabels([sp.label(m) for m in mods])
    ax.set_ylabel("RMS deviation (mm)")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, "rms_by_method", paper=True, modules=mods)   # figure of the scan paper
    plt.show()


def plot_parameter_deviations(modules=None):
    mods = sp.resolve(modules)
    fits = [sp._r(name)["fit"] for name in mods]
    ref = sp.theta_reference()
    cmap = plt.get_cmap("coolwarm")
    colors = [cmap(i / max(len(mods) - 1, 1) * 0.88) for i in range(len(mods))]
    fig, axes = plt.subplots(1, len(sp.PARAM_NAMES),
                             figsize=(max(3.2, 0.45 * len(mods) + 1.4) * len(sp.PARAM_NAMES), 3.2))
    for ax, p in zip(axes, sp.PARAM_NAMES):
        vals = [f["fitted_kwargs"][p] - ref[p] for f in fits]
        errs = [f["param_std"][f["free_params"].index(p)] for f in fits]
        ax.axhline(0, color="0.6", lw=0.8, ls="--")
        ax.errorbar(range(len(mods)), vals, yerr=errs, fmt="o", capsize=3,
                    color="#00549f", ecolor="0.4", markersize=6)
        for i, (v, c) in enumerate(zip(vals, colors)):
            ax.scatter([i], [v], color=c, zorder=5, s=40)
        ax.set_xticks(range(len(mods)))
        ax.set_xticklabels([sp.label(m) for m in mods], rotation=90 if len(mods) > 4 else 0)
        ax.set_title(p); ax.set_ylabel("fitted - cast" if sp.CAST else "fitted - nominal")
    fig.suptitle(r"Method 1 -- as-built parameter deviations (error bars: per-fit 1$\sigma$)")
    fig.tight_layout()
    _save(fig, "parameter_deviations", modules=mods)
    plt.show()


# ===================================================================
# further scans: change between two epochs, batches side by side
# ===================================================================

def topview_epoch_change(modules="E"):
    """Top view of the change of each specimen scanned twice in the set
    (sp.epoch_change), one column per specimen: (a) the signed distance of
    the later scan surface to the earlier one after aligning the two
    scans onto each other, (b) dh = h_scan(later) - h_scan(earlier) at
    the paired full-resolution columns. One shared diverging scale per
    row, ends at the pooled extremes, zero at the neutral centre."""
    pairs = sp.epoch_pairs(modules)
    E = [sp.EPOCHS.get(p) or sp.epoch_change(*p) for p in pairs]
    c_lo, c_hi = min(e["d_change"].min() for e in E), max(e["d_change"].max() for e in E)
    h_lo, h_hi = min(e["dh"].min() for e in E), max(e["dh"].max() for e in E)
    fig, axes = plt.subplots(2, len(E), figsize=(3.9 * len(E), 9), squeeze=False,
                             constrained_layout=True)
    for j, e in enumerate(E):
        for ax in axes[:, j]:
            _draw_outline(ax)
        ttl = f"{sp.label(e['first'])} to {sp.label(e['second'])}"
        sm1 = axes[0, j].scatter(e["points"][:, 0], e["points"][:, 1], c=e["d_change"],
                                 cmap="coolwarm", norm=_div_norm(c_lo, c_hi), s=3,
                                 rasterized=True, zorder=2)
        axes[0, j].set_title(f"{ttl}\nsurface: mean {e['stats_change']['mean_signed']:+.2f}, "
                             f"rms {e['stats_change']['rms']:.2f} mm", fontsize=11)
        sm2 = axes[1, j].scatter(e["dh_points"][:, 0], e["dh_points"][:, 1], c=e["dh"],
                                 cmap="coolwarm", norm=_div_norm(h_lo, h_hi), s=7,
                                 rasterized=True, zorder=2)
        axes[1, j].set_title(f"{ttl}\n$\\Delta h$: mean {e['stats_dh']['mean_signed']:+.2f}, "
                             f"rms {e['stats_dh']['rms']:.2f} mm", fontsize=11)
        axes[1, j].set_xlabel("x (mm)", fontsize=12)
    for i in range(2):
        axes[i, 0].set_ylabel("y (mm)", fontsize=12)
    _cbar(fig, sm1, list(axes[0, :]), "later surface - earlier surface (mm)", c_lo, c_hi,
          fmt="{:+.1f}")
    _cbar(fig, sm2, list(axes[1, :]),
          r"$h_{\mathrm{scan}}^{\mathrm{later}}-h_{\mathrm{scan}}^{\mathrm{earlier}}$ (mm)",
          h_lo, h_hi, fmt="{:+.1f}")
    _save(fig, "epoch_change", modules=modules)
    plt.show()


def k3d_epoch_change(specimen="E01", modules="E", pct=99.0):
    """The surface change of one specimen between its two scans in 3D: the
    later aligned scan mesh mapped into the earlier scan's frame by the ICP
    transform of sp.epoch_change, each vertex coloured by its signed
    distance d to the earlier scan surface (positive = later surface
    outside the earlier one), both read from the cached epoch result. Faces with a vertex farther than the cover
    bound have no counterpart in the earlier scan and stay grey. coolwarm
    symmetric about zero; the scale ends at the `pct` percentile of |d|
    pooled over the specimens of `modules` (the true extremes sit at the
    cover bound of +-5 mm and would wash the field out), printed with the
    true extremes."""
    pairs = sp.epoch_pairs(modules)
    E = {sp.SCAN_REGISTRY[p[0]]["specimen"]: sp.EPOCHS.get(p) or sp.epoch_change(*p)
         for p in pairs}
    e = E[specimen]
    lim = float(np.percentile(np.abs(np.concatenate([x["d_change"] for x in E.values()])), pct))
    mB = sp.get_aligned_mesh(e["second"])
    V, d = trimesh.transform_points(mB.vertices, e["T"]), e["vertex_d"]
    if len(d) != len(V):
        raise ValueError(f"the cached epoch change of {specimen} belongs to another aligned "
                         f"mesh of {e['second']}; sp.epoch_change_table(recalculate=True)")
    inside = np.abs(d) <= e["cover"]
    covered = inside[mB.faces].all(axis=1)
    sc = e["stats_change"]
    ttl = f"{sp.label(e['first'])} to {sp.label(e['second'])}"
    print(f"{ttl}: surface change mean {sc['mean_signed']:+.2f} mm, rms {sc['rms']:.2f} mm, "
          f"P95 |d| {sc['p95_abs']:.2f} mm, scan-to-scan ICP RMS {e['icp_rms']:.2f} mm")
    print(f"color scale: [-{lim:.2f}, +{lim:.2f}] mm = P{pct:g} of |d| over "
          f"{', '.join(E)}; true extremes [{d[inside].min():+.2f}, {d[inside].max():+.2f}] mm; "
          f"grey = no counterpart ({100 * (1 - covered.mean()):.1f} % of faces)")
    faces = mB.faces.astype(np.uint32)
    obj = k3d.mesh(V.astype(np.float32), faces[covered], attribute=d.astype(np.float32),
                   color_map=_mpl_to_k3d_colormap("coolwarm"), color_range=[-lim, lim],
                   flat_shading=False, side="double", name=f"{ttl} change (mm)")
    plot = k3d.plot(grid_visible=True, colorbar_object_id=obj.id, height=600)
    plot += obj
    if (~covered).any():
        plot += k3d.mesh(V.astype(np.float32), faces[~covered], color=0x999999,
                         flat_shading=False, side="double", name="no counterpart")
    plot += k3d.text2d(f"{ttl}, later surface - earlier surface (mm)", position=(0.02, 0.02),
                       reference_point="lt", color=0x000000, size=1.1, label_box=True,
                       name="title")
    plot += k3d.text2d(f"scale +-{lim:.2f} mm (P{pct:g})", position=(0.99, 0.04),
                       reference_point="rt", color=0x000000, size=0.9, label_box=True,
                       name="scale")
    return add_k3d_axes(plot)


def topview_epoch_themes(modules="E"):
    """Top view of the change of the three themes of Secs. 6-8 between the
    two scans of each specimen (sp._epoch_themes, the later scan in the
    earlier scan's frame), one column per specimen: (a) thickness change
    per wall from the two-face model, at the wall centroid, (b) signed
    change of the dip of the facet normal per facet, (c) change of the
    facet offset per facet, at the nominal facet centroids. Filled
    markers are the rows that enter the summaries (`ok`), hollow grey
    ones the facets too small for a stable plane fit and the walls with a
    one-sided coverage, whose values stay in the tables. One shared
    diverging scale per row over the filled markers, ends at the pooled
    extremes, zero at the neutral centre."""
    pairs = sp.epoch_pairs(modules)
    E = [sp.EPOCHS.get(p) or sp.epoch_change(*p) for p in pairs]
    rng = {}
    for key, tab in (("ddt", "walls"), ("dphi", "facets"), ("do", "facets")):
        v = np.concatenate([e[tab].loc[e[tab]["ok"], key].to_numpy(float) for e in E])
        rng[key] = (float(np.nanmin(v)), float(np.nanmax(v)))
    fig, axes = plt.subplots(3, len(E), figsize=(3.9 * len(E), 13.2), squeeze=False,
                             constrained_layout=True)
    sms = []
    for j, e in enumerate(E):
        for ax in axes[:, j]:
            _draw_outline(ax)
        ttl = f"{sp.label(e['first'])} to {sp.label(e['second'])}"
        w, f = e["walls"], e["facets"]
        w, f = w[w["ok"]], f[f["ok"]]
        sms = []
        for i, (tab, key) in enumerate((("walls", "ddt"), ("facets", "dphi"), ("facets", "do"))):
            t = e[tab]
            ok = t["ok"].to_numpy(bool)
            # rows left out of the summary (small facets, a one-sided wall):
            # hollow grey, their value not drawn
            axes[i, j].scatter(t["x"][~ok], t["y"][~ok], facecolors="none", edgecolors="0.6",
                               s=60, linewidths=0.6, zorder=2)
            sms.append(axes[i, j].scatter(t["x"][ok], t["y"][ok], c=t[key][ok], cmap="coolwarm",
                                          norm=_div_norm(*rng[key]), s=110, edgecolors="k",
                                          linewidths=0.4, zorder=3))
        axes[0, j].set_title(f"{ttl}\n$\\Delta\\delta t$: mean {w['ddt'].mean():+.2f}, "
                             f"rms {np.sqrt((w['ddt']**2).mean()):.2f} mm", fontsize=11)
        axes[1, j].set_title(f"$\\Delta\\varphi$: mean {f['dphi'].mean():+.2f}, "
                             f"rms {np.sqrt((f['dphi']**2).mean()):.2f} deg", fontsize=11)
        axes[2, j].set_title(f"$\\Delta o_k$: mean {f['do'].mean():+.2f}, "
                             f"rms {np.sqrt((f['do']**2).mean()):.2f} mm", fontsize=11)
        axes[2, j].set_xlabel("x (mm)", fontsize=12)
    for i, lab in enumerate(("(a) $\\Delta\\delta t$ per wall",
                             "(b) $\\Delta\\varphi$ per facet",
                             "(c) $\\Delta o_k$ per facet")):
        axes[i, 0].set_ylabel(f"{lab}\ny (mm)", fontsize=12)
    _cbar(fig, sms[0], list(axes[0, :]), r"$\delta t^{\mathrm{later}}-\delta t^{\mathrm{earlier}}$ (mm)",
          *rng["ddt"], fmt="{:+.2f}")
    _cbar(fig, sms[1], list(axes[1, :]), r"$\varphi^{\mathrm{later}}-\varphi^{\mathrm{earlier}}$ (deg)",
          *rng["dphi"], fmt="{:+.2f}")
    _cbar(fig, sms[2], list(axes[2, :]), r"$o_k^{\mathrm{later}}-o_k^{\mathrm{earlier}}$ (mm)",
          *rng["do"], fmt="{:+.2f}")
    _save(fig, "epoch_themes", modules=modules)
    plt.show()


#: batch colour (identity) and marker (secondary encoding); filled = later
#: scan, hollow = scan at demoulding
_BATCH_STYLE = {"M": ("k", "o"), "E": ("#00549f", "s"), "EK": ("#cc071e", "^")}


def plot_batch_comparison(modules=None):
    """Scans side by side, one marker per scan: the mean and P95 of
    h_scan - h_analytical, the positioning RMS, and the Method-1
    deviations of the fold angle gamma and the thickening factor h.
    Colour and marker = batch (M black circles, E blue squares, EK red
    triangles); hollow = scanned at demoulding (d0)."""
    mods = sp.resolve(modules)
    df = sp.scan_overview_table(mods)
    cols = [("dh_mean", r"mean $h_{\mathrm{scan}}-h_{\mathrm{analytical}}$ (mm)"),
            ("dh_p95", r"P95 $h_{\mathrm{scan}}-h_{\mathrm{analytical}}$ (mm)"),
            ("d_pos_rms", r"RMS $d_{\mathrm{pos}}$ (mm)"),
            ("fit_gamma", r"$\hat\gamma-\gamma_{\mathrm{ref}}$ (deg)"),
            ("fit_h", r"$\hat h-h_{\mathrm{ref}}$ (mm)")]
    th = sp.theta_reference()
    ref = {"fit_gamma": np.degrees(th["gamma"]), "fit_h": th["h"]}
    fig, axes = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.6 + 0.12 * len(mods)),
                             constrained_layout=True)
    y = np.arange(len(mods))[::-1]
    for ax, (col, lab) in zip(axes, cols):
        v = df[col].to_numpy(float) - ref.get(col, 0.0)
        if col != "d_pos_rms":                       # signed quantities: zero = design
            ax.axvline(0, color="0.6", lw=0.8, ls="--")
        for k, name in enumerate(mods):
            c, mk = _BATCH_STYLE.get(df.loc[name, "group"], ("0.4", "o"))
            fresh = df.loc[name, "age_d"] == 0
            ax.scatter(v[k], y[k], marker=mk, s=46, color="none" if fresh else c,
                       edgecolors=c, linewidths=1.2, zorder=3)
        ax.set_xlabel(lab, fontsize=10)
        ax.set_yticks(y); ax.set_yticklabels([sp.label(m) for m in mods], fontsize=9)
        ax.grid(axis="x", color="0.9", lw=0.6)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    handles = [Line2D([], [], ls="", marker=mk, color=c, label=g)
               for g, (c, mk) in _BATCH_STYLE.items() if (df["group"] == g).any()]
    if (df["age_d"] == 0).any():
        handles.append(Line2D([], [], ls="", marker="s", markerfacecolor="none",
                              markeredgecolor="0.3", label="d0 (at demoulding)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False)
    _save(fig, "batch_comparison", modules=mods)
    plt.show()
