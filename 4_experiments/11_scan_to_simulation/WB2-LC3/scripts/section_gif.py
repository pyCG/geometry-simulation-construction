"""Animated sweep of the cutting plane over one scanned module, as a GIF.

The explorer page moves the plane in 5 mm steps and the old GIF showed only
25 of those stations, so the profile jumped from frame to frame.  Here every
frame is its own cut, a couple of millimetres from the last one, and the
frames play at video rate, so the plane is seen gliding over the module
rather than hopping between stations.

Same picture as the explorer: the analytical section in black, the aligned
scan dashed in the house red, above each mark the design thickness h (black)
and the scanned thickness h_scan (red) read across the wall along the drawn
arrow, and a top view of the scanned thickness h_scan with the cut drawn across
it.  The top view's colour scale holds the red numbers too: 0 to the larger of
the two maxima, rounded up to 5 mm.  The axes are fixed for the whole sweep, so
only the profile moves.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np

import scan_pipeline as sp
import scan_plots as pl
import scan_explorer as sx

RED = "#cc071e"


def _arrow(ax, w, col, alpha=1.0):
    if w is None:
        return None
    return ax.annotate("", xy=(w[3], w[4]), xytext=(w[1], w[2]),
                       arrowprops=dict(arrowstyle="<->", color=col, lw=0.9,
                                       alpha=alpha, shrinkA=0, shrinkB=0,
                                       mutation_scale=7), zorder=5)


def export_section_gif(module="M4", axis=1, step=2.0, fps=25, eps=sx.EPS,
                       path=None, dpi=256):
    """Write the sweep of ``module`` with the plane at ``axis`` = const.

    ``axis`` = 1 cuts at y = const and sweeps from the bottom of the top view
    to the top; ``step`` is the plane advance per frame in mm.  A ``path``
    ending in .mp4 writes an H.264 video instead of the GIF (figure 15 x 5 in
    at ``dpi``, so dpi 200 gives 3000 x 1000 px), with the sweep played up and
    back down so that it loops without a jump.  Returns the path written.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    cut, other = ("y", "x") if axis == 1 else ("x", "y")
    path = Path(path or f"Output/scan_section_sweep_{module}_{cut}.gif")
    mesh, nom = sp.get_aligned_mesh(module), sp.nominal_mesh

    # the sweep runs over the part of the module the scan covers, so no
    # frame shows a nominal profile with nothing to compare it to
    lo = float(mesh.bounds[0][axis]) + 1.0
    hi = float(mesh.bounds[1][axis]) - 1.0
    stations = np.arange(lo, hi + 1e-9, step)

    b = np.vstack([nom.bounds, mesh.bounds])
    blo, bhi = b[0::2].min(axis=0), b[1::2].max(axis=0)
    bounds = [float(blo[0]), float(bhi[0]), float(blo[1]), float(bhi[1])]
    other_i = 1 - axis
    win = (blo[other_i] - 10.0, bhi[other_i] + 10.0,
           blo[2] - 5.0, bhi[2] + 5.0)
    marks = sx._marks(axis, float(blo[other_i]), float(bhi[other_i]))

    # one scale for the top view and the red numbers over the marks: both are the scanned
    # thickness h_scan, the numbers read across the wall on the cut, so they can exceed the
    # largest value of the top-view points; the scale reaches the larger of the two
    rows = [(sx._wall_row(nom, axis, st, marks), sx._wall_row(mesh, axis, st, marks)) for st in stations]
    sec_max = max(c[0] for _wn, ws in rows for c in ws if c is not None)
    _, dlims = sx._plan_maps(bounds, thickness=True, modules=[module])
    dhi = 5.0 * np.ceil(max(sec_max, dlims[module][1]) / 5.0)
    maps, _ = sx._plan_maps(bounds, thickness=True, vmax=dhi, modules=[module])
    field = plt.imread(io.BytesIO(base64.b64decode(maps[module])), format="png")

    # ── the fixed part of the picture ──────────────────────────────────────
    fig = plt.figure(figsize=(15.0, 5.0), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.050, 0.14, 0.64, 0.62])
    ax.set_xlim(win[0], win[1]); ax.set_ylim(win[2], win[3])
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_xlim(win[0], win[1]); ax.set_ylim(win[2], win[3])
    ax.grid(True, color="0.93", lw=0.7); ax.set_axisbelow(True)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlabel(f"{other} [mm]"); ax.set_ylabel("z [mm]")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.plot([], [], color="k", lw=1.3, label="analytical geometry")
    ax.plot([], [], color=RED, lw=1.3, ls=(0, (5, 3)), label="aligned scan")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2,
              frameon=False, fontsize=9)
    fig.text(0.050, 0.955, "at each mark [mm]:", fontsize=9, color="0.35")
    fig.text(0.140, 0.955, "design h", fontsize=9, color="k")
    fig.text(0.190, 0.955, "scan h$_{scan}$", fontsize=9, color=RED, weight="bold")
    title = fig.text(0.40, 0.955, "", fontsize=12, weight="bold", ha="center")

    axp = fig.add_axes([0.745, 0.10, 0.17, 0.80])
    axp.imshow(field, extent=bounds, origin="upper", interpolation="bilinear")
    axp.set_xlim(bounds[0], bounds[1]); axp.set_ylim(bounds[2], bounds[3])
    axp.set_aspect("equal"); axp.set_axis_off()
    axp.set_title(f"{module}, top view", fontsize=9)
    # the colour scale of the field: the scanned thickness, 0 to the scale that also holds the numbers
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MultipleLocator
    fig.canvas.draw()                          # so axp has its final, equal-aspect box
    pb = axp.get_position()
    cax = fig.add_axes([pb.x1 + 0.008, pb.y0 + 0.1 * pb.height, 0.008, 0.8 * pb.height])
    cb = fig.colorbar(ScalarMappable(Normalize(vmin=0.0, vmax=dhi), "coolwarm"), cax=cax)
    cb.ax.yaxis.set_major_locator(MultipleLocator(5))
    cb.ax.tick_params(labelsize=8)
    cb.set_label(f"h$_{{scan}}$ [mm], {module}", fontsize=8)
    if axis == 1:
        cl = [axp.plot(bounds[:2], [0, 0], color="#111", lw=2.6)[0],
              axp.plot(bounds[:2], [0, 0], color="w", lw=1.0, ls=(0, (4, 3)))[0]]
    else:
        cl = [axp.plot([0, 0], bounds[2:], color="#111", lw=2.6)[0],
              axp.plot([0, 0], bounds[2:], color="w", lw=1.0, ls=(0, (4, 3)))[0]]

    ytxt_n = win[3] + 0.20 * (win[3] - win[2])
    ytxt_s = win[3] + 0.09 * (win[3] - win[2])
    for m in marks:
        ax.plot([m, m], [win[2], win[3]], color="#00549f", lw=0.6,
                ls=(0, (2, 3)), alpha=0.45, zorder=1)
    t_nom = [ax.text(m, ytxt_n, "", ha="center", fontsize=9, color="k",
                     clip_on=False) for m in marks]
    t_scn = [ax.text(m, ytxt_s, "", ha="center", fontsize=9, color=RED,
                     weight="bold", clip_on=False) for m in marks]

    # ── one cut per frame ──────────────────────────────────────────────────
    frames, dyn = [], []
    for k, st in enumerate(stations):
        for a in dyn:
            a.remove()
        dyn = []
        for L in sx._profile(nom, axis, st, eps):
            P = np.asarray(L).reshape(-1, 2)
            dyn += ax.plot(P[:, 0], P[:, 1], color="k", lw=1.3, zorder=3)
        for L in sx._profile(mesh, axis, st, eps):
            P = np.asarray(L).reshape(-1, 2)
            dyn += ax.plot(P[:, 0], P[:, 1], color=RED, lw=1.3,
                           ls=(0, (5, 3)), zorder=4)
        wn, ws = rows[k]
        for j in range(len(marks)):
            t_nom[j].set_text("–" if wn[j] is None else f"{wn[j][0]:.1f}")
            t_scn[j].set_text("–" if ws[j] is None else f"{ws[j][0]:.1f}")
            for w, col, al in ((ws[j], RED, 1.0), (wn[j], "k", 0.35)):
                a = _arrow(ax, w, col, al)
                if a is not None:
                    dyn.append(a)
        for c in cl:
            if axis == 1:
                c.set_ydata([st, st])
            else:
                c.set_xdata([st, st])
        title.set_text(f"{module}: section at {cut} = {st:+.0f} mm")

        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))

    if path.suffix == ".mp4":
        import imageio_ffmpeg
        path.parent.mkdir(parents=True, exist_ok=True)
        seq = frames + frames[-2:0:-1]                    # up and back down: a seamless loop
        writer = imageio_ffmpeg.write_frames(str(path), frames[0].size, fps=fps, codec="libx264",
                                             pix_fmt_out="yuv420p", macro_block_size=2, quality=None,
                                             output_params=["-crf", "18", "-preset", "slow",
                                                            "-movflags", "+faststart"])
        writer.send(None)
        for f in seq:
            writer.send(np.asarray(f))
        writer.close()
        plt.close(fig)
        print(f"{len(seq)} frames ({len(frames)} cuts {step:g} mm apart, up and back), "
              f"{len(seq) / fps:.1f} s, {frames[0].size[0]} x {frames[0].size[1]} px, "
              f"{path.stat().st_size / 1e6:.1f} MB -> {path}")
        return path

    # one palette for every frame, so colours do not flicker between frames
    pal = frames[len(frames) // 2].quantize(colors=255, method=Image.Quantize.FASTOCTREE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    q[0].save(path, save_all=True, append_images=q[1:], duration=round(1000 / fps),
              loop=0, optimize=False, disposal=1)
    plt.close(fig)
    print(f"{len(q)} frames, {step:g} mm apart, {len(q) / fps:.1f} s, "
          f"{path.stat().st_size / 1e6:.1f} MB -> {path}")
    return path
