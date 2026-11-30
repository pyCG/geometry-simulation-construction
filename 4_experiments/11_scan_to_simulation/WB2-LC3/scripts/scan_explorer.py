"""Interactive cross-section explorer for the scan comparison.

The notebook cuts the aligned scan and the analytical geometry with a few
fixed planes (x = -300, -200, ... ).  This writes a standalone HTML page that
does the same thing with a slider: the cutting plane moves continuously along
x or along y, and the profile of the scan is drawn over the profile of the
analytical geometry at that station.

Every section is precomputed here, because the meshes are too large to ship
to a browser: each one is cut with ``trimesh``, the resulting segment soup is
chained into polylines and simplified to a tolerance well below the deviations
being looked at, so a whole sweep costs a few hundred kilobytes.

Colours follow PLOTTING_CONVENTIONS.md: the analytical geometry black, the
scan in the house red.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import scan_pipeline as sp
import scan_plots as pl

#: station step and the simplification tolerance, both in mm.  The tolerance
#: is an order below the deviations the notebook reports, so simplification
#: cannot hide what the page is for.
STEP = 5.0
EPS = 0.2


# ─── geometry: segment soup -> simplified polylines ─────────────────────────

def _chain(seg, tol=1e-6):
    """Join the (n, 2, 2) segments of one section end to end into polylines.

    The walk follows unused segments, not unused points, so a closed section
    comes back to its first point and is drawn closed, and an open one is
    started from one of its ends, so no segment is left out.
    """
    if len(seg) == 0:
        return []
    key = lambda p: (round(float(p[0]) / tol), round(float(p[1]) / tol))
    adj, pos, edges = {}, {}, []
    for a, b in seg:
        ka, kb = key(a), key(b)
        if ka == kb:
            continue
        pos[ka], pos[kb] = a, b
        adj.setdefault(ka, []).append(len(edges))
        adj.setdefault(kb, []).append(len(edges))
        edges.append((ka, kb))

    used = [False] * len(edges)

    def walk(start):
        line, cur = [pos[start]], start
        while True:
            e = next((i for i in adj[cur] if not used[i]), None)
            if e is None:
                return line
            used[e] = True
            a, b = edges[e]
            cur = b if a == cur else a
            line.append(pos[cur])

    lines = []
    ends = [k for k in adj if len(adj[k]) % 2 == 1]         # open chains first, from an end
    for start in ends + list(adj):
        while any(not used[i] for i in adj[start]):
            line = walk(start)
            if len(line) > 1:
                lines.append(np.asarray(line, dtype=float))
    return lines


def _rdp(P, eps):
    """Ramer-Douglas-Peucker on one polyline, iteratively (sections are long)."""
    n = len(P)
    if n < 3:
        return P
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        d = P[j] - P[i]
        L = float(np.hypot(*d))
        Q = P[i + 1:j] - P[i]
        dist = (np.hypot(*Q.T) if L < 1e-12
                else np.abs(d[0] * Q[:, 1] - d[1] * Q[:, 0]) / L)
        k = int(np.argmax(dist)) + i + 1
        if dist[k - i - 1] > eps:
            keep[k] = True
            stack += [(i, k), (k, j)]
    return P[keep]


def _profile(mesh, axis, station, eps=EPS, nd=1):
    """One section as a list of flat [x0, y0, x1, y1, ...] polylines."""
    lines = _chain(pl._section_segments(mesh, axis, float(station)))
    out = []
    for L in lines:
        S = _rdp(L, eps)
        if len(S) > 1:
            out.append([round(float(v), nd) for v in S.ravel()])
    return out


def _plan_edges(nd=1, tol=0.05):
    """Unique edges of the analytical module projected to the base plane.

    The inset needs a top view of the module, not its bounding box, so the
    crease pattern is taken straight from the faces the nominal geometry is
    built from.  Edges that coincide in plan, which is most of them because
    the plate is an extrusion, are merged, and the ones that project to a
    point, the vertical walls, are dropped.
    """
    X = np.asarray(sp.X_nom, dtype=float)
    seen, out = set(), []
    for face in sp.faces_nom:
        f = list(face)
        for i in range(len(f)):
            p0, p1 = X[f[i]][:2], X[f[(i + 1) % len(f)]][:2]
            if np.hypot(*(p1 - p0)) < tol:
                continue
            a = (round(float(p0[0]) / tol), round(float(p0[1]) / tol))
            b = (round(float(p1[0]) / tol), round(float(p1[1]) / tol))
            k = (a, b) if a <= b else (b, a)
            if k in seen:
                continue
            seen.add(k)
            out.append([round(float(p0[0]), nd), round(float(p0[1]), nd),
                        round(float(p1[0]), nd), round(float(p1[1]), nd)])
    return out


def _plan_maps(bounds, px=760, dpi=130, thickness=False, vmax=None, modules=None):
    """Top view of the mould-deformation field, one PNG per module.

    The inset has to say more than where the cut is: it carries the same
    ``h_scan - h_analytical`` field that ``scan_plots.topview_h`` draws, on the
    same diverging scale centred at zero, so the profile on the left can be
    read against the deviation pattern it is cutting through.  The field is a
    few thousand points per module, so it is rendered here and embedded as an
    image rather than shipped as geometry.

    The deviation is drawn in bands (``_dev_bands``), white for
    ``|h_scan - h_analytical| <= 0.5`` mm and coolwarm steps away from it, one set
    of bands for every module, so a colour means the same millimetres in M1 to M4.
    The second return value is then ``{"edges": [...], "colors": [...]}``.

    ``thickness=True`` maps the scanned thickness ``h_scan`` itself (z-direction,
    the top row of ``topview_h``) instead, over 0 to the module's largest value, or
    0 to ``vmax`` (one value, or one per module) when the scale must also hold the
    scanned thicknesses printed next to it: the section GIF does this.
    """
    import base64, io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize

    devs = {}
    for name in sp.resolve(modules):
        r = sp._r(name)
        ok = np.isfinite(r["h_analytical"])
        if thickness:
            devs[name] = (r["hz_raw_points"], r["hz_raw_values"])
        else:
            devs[name] = (r["hz_raw_points"][ok], r["hz_raw_values"][ok] - r["h_analytical"][ok])
    if thickness:
        lims = {}
        for name, (_pts, d) in devs.items():
            vm = vmax.get(name) if isinstance(vmax, dict) else vmax
            lims[name] = (0.0, float(vm) if vm else round(float(max(d.max(), 1e-6)), 2))
    else:
        bands = _dev_bands(np.concatenate([d for _p, d in devs.values()]))
        cmap = ListedColormap(bands["colors"])
        dnorm = BoundaryNorm(bands["edges"], cmap.N)

    x0, x1, y0, y1 = bounds
    w = px / dpi
    h = w * (y1 - y0) / (x1 - x0)
    out = {}
    for name, (pts, d) in devs.items():
        if thickness:
            cm, norm = "coolwarm", Normalize(vmin=lims[name][0], vmax=lims[name][1])
        else:
            cm, norm = cmap, dnorm
        fig = plt.figure(figsize=(w, h), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        for poly in sp.faces_nom:                       # the module's own outline
            pv = np.asarray(sp.X_nom)[list(poly) + [list(poly)[0]]]
            ax.plot(pv[:, 0], pv[:, 1], color="0.72", lw=0.4, zorder=1)
        # a thin grey rim on every point: the values near the middle of coolwarm are
        # almost white and would vanish on the white page without it
        ax.scatter(pts[:, 0], pts[:, 1], c=d, cmap=cm, norm=norm,
                   s=22, edgecolors="0.45", linewidths=0.35, rasterized=True, zorder=2)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.set_axis_off()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, transparent=True,
                    bbox_inches=None, pad_inches=0)
        plt.close(fig)
        out[name] = base64.b64encode(buf.getvalue()).decode("ascii")
    return out, (lims if thickness else bands)


#: band edges of the deviation map in mm, mirrored about zero; the white band is
#: |dh| <= 0.5 mm as in scan_plots.topview_h, the outer edge is the data's own
#: extreme rounded out to whole 5 mm
DEV_LEVELS = (0.5, 2.0, 4.0, 6.0, 10.0, 15.0, 20.0, 30.0, 40.0)


def _dev_bands(d):
    """Shared colour bands for ``h_scan - h_analytical``.

    A continuous scale from the minimum to the maximum leaves most of every map
    near white: the pooled range is -13.8 to +16.5 mm while three quarters of M1
    sits inside +-2 mm.  Bands keep the full range and still separate 1 mm from
    5 mm at a glance.  Band k away from zero takes coolwarm at 0.5 +- k/(2n), n the
    band count of the longer side, so equal |dh| reads as equal depth of blue or red.
    """
    import matplotlib
    lo = -5.0 * np.ceil(max(-float(d.min()), 0.5) / 5.0)
    hi = 5.0 * np.ceil(max(float(d.max()), 0.5) / 5.0)
    pos = [v for v in DEV_LEVELS if v < hi] + [hi]
    neg = [v for v in DEV_LEVELS if v < -lo] + [-lo]
    edges = [-v for v in neg[::-1]] + pos
    n = max(len(pos), len(neg)) - 1
    cm = matplotlib.colormaps["coolwarm"]
    hexc = lambda t: matplotlib.colors.to_hex(cm(t))
    colors = ([hexc(0.5 - k / (2 * n)) for k in range(len(neg) - 1, 0, -1)] + ["#ffffff"]
              + [hexc(0.5 + k / (2 * n)) for k in range(1, len(pos))])
    return {"edges": [float(e) for e in edges], "colors": colors}


#: where the across-wall thickness is read on every cut, as in
#: scan_pipeline.SECTION_MARKS; a cut at x = const gets a ladder of the same
#: kind over the depth of the module instead
MARKS_X = [-250, -170, -135, -60, 0, 60, 135, 170, 250]


def _marks(axis, lo, hi):
    if axis == 1:
        return [float(m) for m in MARKS_X]
    step, pad = 100.0, 40.0
    n = int((hi - lo - 2 * pad) // step)
    first = round((lo + pad + (hi - lo - 2 * pad - n * step) / 2) / 10) * 10
    return [float(first + i * step) for i in range(n + 1)]


def _wall_at(segs, x0):
    """Across-wall thickness at ``x0`` and the segment it is measured over.

    The same construction the static cut figures draw: the wall normal is
    taken from the two face slopes either side of the mark, from the top face
    alone where the two disagree by more than 25 degrees, which is what
    happens at a kink; the measuring segment is then centred on the midpoint
    of the crossings and runs along that normal.  Returns
    ``(thickness, x1, z1, x2, z2)`` or ``None``.
    """
    if len(segs) == 0:
        return None
    zs = pl._x_crossings(segs, float(x0))
    if len(zs) < 2:
        return None
    v = pl._across_wall(segs, float(x0))
    if v is None or not np.isfinite(v):
        return None
    za = pl._x_crossings(segs, float(x0) - 6.0)
    zb = pl._x_crossings(segs, float(x0) + 6.0)
    if len(za) >= 2 and len(zb) >= 2:
        m_top = (zb[-1] - za[-1]) / 12.0
        m_bot = (zb[0] - za[0]) / 12.0
        slope = (m_top if abs(math.degrees(math.atan(m_top) - math.atan(m_bot))) > 25
                 else 0.5 * (m_top + m_bot))
    else:
        slope = 0.0
    beta = math.atan(slope)
    ux, uz = -math.sin(beta), math.cos(beta)
    mx, mz = float(x0), 0.5 * (zs[0] + zs[-1])
    return (round(float(v), 2),
            round(mx - 0.5 * v * ux, 2), round(mz - 0.5 * v * uz, 2),
            round(mx + 0.5 * v * ux, 2), round(mz + 0.5 * v * uz, 2))


def _wall_row(mesh, axis, station, marks):
    """Thickness and measuring segment at each mark of one section.

    The number is the one the static cut figures print: the vertical extent of
    the section at the mark, turned into a thickness across the wall by the
    local slope of the trace (``scan_plots._across_wall``).
    """
    segs = pl._section_segments(mesh, axis, float(station))
    return [_wall_at(segs, m) for m in marks]


def _stations(lo, hi, step):
    """Station ladder just inside the bounds, so every cut returns something."""
    lo, hi = float(lo) + 1.0, float(hi) - 1.0
    n = max(int(np.floor((hi - lo) / step)), 1)
    return [round(lo + i * step, 2) for i in range(n + 1)]


# ─── the page ───────────────────────────────────────────────────────────────

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Scan cross-section explorer</title>
<style>
body{font:13px/1.45 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:0;padding:14px 18px;color:#1c1c1c;background:#faf9f7}
h1{font-size:15px;font-weight:600;margin:0 0 10px}
header{display:flex;flex-wrap:wrap;gap:16px;align-items:center;padding:10px 12px;background:#fff;border:1px solid #e6e5e1;border-radius:6px}
.grp{display:flex;gap:8px;align-items:center}
.grp b{font-weight:600;font-size:12px;color:#555}
label.r{display:flex;gap:4px;align-items:center;font-size:12px}
input[type=range]{width:420px}
#st{font-variant-numeric:tabular-nums;font-weight:600;min-width:120px}
main{display:grid;grid-template-columns:1fr 330px;gap:14px;margin-top:12px}
.panel{background:#fff;border:1px solid #e6e5e1;border-radius:6px;padding:10px 12px}
.panel h2{font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:#666;margin:0 0 8px}
svg{width:100%;display:block}
.legend{display:flex;gap:16px;font-size:12px;margin-top:6px;align-items:center}
.sw{display:inline-block;width:22px;height:0;border-top:2px solid #000;margin-right:5px;vertical-align:middle}
.sw.scan{border-top:2px dashed #cc071e}
table{border-collapse:collapse;font-size:12px;width:100%}
td{padding:2px 4px;border-bottom:1px solid #f0efec}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.note{color:#777;font-size:11px;margin:4px 0 6px}
.cbar{display:flex;height:11px;margin:2px 8px 0;border:1px solid #999}
.cbar div{flex:1}
.cbar div+div{border-left:1px solid rgba(0,0,0,.18)}
.cticks{position:relative;height:15px;margin:0 8px 3px;font-size:10px;color:#555;font-variant-numeric:tabular-nums}
.cticks span{position:absolute;top:1px;transform:translateX(-50%)}
.cticks span::before{content:"";position:absolute;left:50%;top:-3px;height:3px;border-left:1px solid #999}
</style></head><body>
<h1>Cross-sections of the aligned scan against the analytical geometry &mdash; move the plane along x or along y</h1>
<header>
 <div class="grp"><b>module</b><span id="mods"></span></div>
 <div class="grp"><b>cut</b>
   <label class="r"><input type="radio" name="ax" value="0" checked> x = const</label>
   <label class="r"><input type="radio" name="ax" value="1"> y = const</label></div>
 <div class="grp"><b>z scale</b><select id="zex">
   <option value="1">&times;1 (true shape)</option><option value="2">&times;2</option>
   <option value="5">&times;5</option><option value="10">&times;10</option></select></div>
 <div class="grp"><b>station</b><input id="sl" type="range" step="1"><span id="st"></span></div>
</header>
<main>
 <section class="panel"><h2 id="ttl">Section</h2>
  <svg id="sec" viewBox="0 0 1000 470"></svg>
  <div class="legend"><span><span class="sw"></span>analytical geometry</span>
   <span><span class="sw scan"></span>aligned scan</span>
   <span class="note">at each mark, in mm: the <b style="color:#000">design thickness h</b> above, the <b style="color:#cc071e">scanned thickness h<sub>scan</sub></b> below, both across the wall along the arrow; the top view shows the deviation h<sub>scan</sub> &minus; h</span></div>
 </section>
 <section class="panel"><h2>Top view: the cut on the h field</h2>
  <svg id="plan" viewBox="0 0 300 430"></svg>
  <div id="scale" class="note"></div>
  <table id="info"></table>
 </section>
</main>
<script>
const CFG = __CONFIG__;
const $ = id => document.getElementById(id);
const axSel = () => +document.querySelector('input[name="ax"]:checked').value;
const modSel = () => document.querySelector('input[name="mod"]:checked').value;

$("mods").innerHTML = CFG.modules.map((m, i) =>
  `<label class="r"><input type="radio" name="mod" value="${m}"${i ? "" : " checked"}> ${(CFG.labels || {})[m] || m}</label>`).join(" ");

function frame(svg, x0, x1, y0, y1, pad, zex) {   // fit a fixed window into the viewBox
  zex = zex || 1;
  const vb = svg.viewBox.baseVal, W = vb.width, H = vb.height;
  const dx = Math.max(x1 - x0, 1e-9), dy = Math.max(y1 - y0, 1e-9);
  const s = Math.min((W - 2*pad) / dx, (H - 2*pad) / dy);
  // z may be exaggerated to read a deviation, but never past the box
  const sz = Math.min(s * zex, (H - 2*pad) / dy);
  const ox = (W - s * (x1 + x0)) / 2, oy = (H + sz * (y1 + y0)) / 2;
  return {s, sz, ox, oy, x0, x1, y0, y1,
          X: v => s * v + ox, Y: v => oy - sz * v};         // z upwards
}
const step = span => {                    // a round grid step, 4 to 10 lines
  const r = Math.pow(10, Math.floor(Math.log10(span / 5)));
  return [1, 2, 5, 10].map(f => f * r).find(v => span / v <= 10) || r * 10;
};
function arrow(T, x1, z1, x2, z2, col, op) {
  // a double-headed dimension arrow between two points given in section
  // coordinates; the heads are drawn as triangles so no <defs> are needed
  const ax = T.X(x1), ay = T.Y(z1), bx = T.X(x2), by = T.Y(z2);
  const dx = bx - ax, dy = by - ay, L = Math.hypot(dx, dy) || 1;
  const ux = dx / L, uy = dy / L, px = -uy, py = ux;
  const hl = Math.min(5.5, L * 0.42), hw = 2.1;
  const head = (tx, ty, sx, sy) =>
    `<path d="M${tx.toFixed(1)},${ty.toFixed(1)} L${(tx - sx*hl + px*hw).toFixed(1)},${(ty - sy*hl + py*hw).toFixed(1)} `
    + `L${(tx - sx*hl - px*hw).toFixed(1)},${(ty - sy*hl - py*hw).toFixed(1)} Z" fill="${col}" opacity="${op || 1}"/>`;
  return `<line x1="${ax.toFixed(1)}" y1="${ay.toFixed(1)}" x2="${bx.toFixed(1)}" y2="${by.toFixed(1)}" `
       + `stroke="${col}" stroke-width="0.9" opacity="${op || 1}"/>`
       + head(bx, by, ux, uy) + head(ax, ay, -ux, -uy);
}
const poly = (L, T, col, dash) =>
  `<polyline points="${L.map((v, i) => i % 2 ? T.Y(v) : T.X(v)).reduce((a, v, i) =>
     i % 2 ? a + "," + v.toFixed(1) + " " : a + v.toFixed(1), "")}" fill="none" stroke="${col}" stroke-width="1.3"${
     dash ? ' stroke-dasharray="5,3"' : ""} stroke-linejoin="round"/>`;

function draw() {
  const a = axSel(), m = modSel(), A = CFG.ax[a], k = +$("sl").value;
  const stn = A.stations[k];
  const nom = A.nominal[k] || [], scn = (A.scan[m] || [])[k] || [];
  const svg = $("sec");
  const zex = +$("zex").value;
  // the window is the same for every station of this axis, so the profile can
  // be watched moving instead of the axes moving under it
  const W = A.lim;
  const T = frame(svg, W[0], W[1], W[2], W[3], 58, zex);
  let s = "";
  // a light grid, with the value written on every second line so the
  // profile can be read off without measuring
  const gx = step(T.x1 - T.x0), gz = step(T.y1 - T.y0), yb = T.Y(T.y0) + 4;
  for (let g = Math.ceil(T.x0 / gx) * gx; g <= T.x1; g += gx) {
    s += `<line x1="${T.X(g)}" y1="${T.Y(T.y0)}" x2="${T.X(g)}" y2="${T.Y(T.y1)}" stroke="#eee" stroke-width="0.8"/>`;
    s += `<text x="${T.X(g)}" y="${yb + 12}" font-size="10" fill="#888" text-anchor="middle">${g}</text>`;
  }
  for (let g = Math.ceil(T.y0 / gz) * gz; g <= T.y1; g += gz) {
    s += `<line x1="${T.X(T.x0)}" y1="${T.Y(g)}" x2="${T.X(T.x1)}" y2="${T.Y(g)}" stroke="#f2f2f0" stroke-width="0.8"/>`;
    s += `<text x="${T.X(T.x0) - 6}" y="${T.Y(g) + 3.5}" font-size="10" fill="#888" text-anchor="end">${g}</text>`;
  }
  s += `<line x1="${T.X(T.x0)}" y1="${T.Y(0)}" x2="${T.X(T.x1)}" y2="${T.Y(0)}" stroke="#ccc" stroke-width="0.9"/>`;
  s += nom.map(L => poly(L, T, "#000", false)).join("");
  s += scn.map(L => poly(L, T, "#cc071e", true)).join("");
  // the across-wall thickness at each mark, as the static cut figures print
  // it: the design value in black, the scanned one in red under it
  const MK = A.marks || [], wn = (A.wall_nom || [])[k] || [], ws = ((A.wall || {})[m] || [])[k] || [];
  const yTop = T.Y(T.y1);                  // the numbers live above the window
  for (let j = 0; j < MK.length; j++) {
    const dn = wn[j], ds = ws[j];
    if (dn == null && ds == null) continue;
    const X = T.X(MK[j]);
    s += `<line x1="${X.toFixed(1)}" y1="${T.Y(T.y0)}" x2="${X.toFixed(1)}" y2="${(yTop - 4).toFixed(1)}" stroke="#00549f" stroke-width="0.6" stroke-dasharray="2,3" opacity="0.45"/>`;
    // the arrow says what is being measured: across the scan wall, along its
    // normal, between the two faces the section crosses at this mark
    if (ds) s += arrow(T, ds[1], ds[2], ds[3], ds[4], "#cc071e");
    if (dn) s += arrow(T, dn[1], dn[2], dn[3], dn[4], "#000", 0.35);
    s += `<text x="${X.toFixed(1)}" y="${(yTop - 20).toFixed(1)}" font-size="10.5" text-anchor="middle" fill="#000">${dn == null ? "–" : dn[0].toFixed(1)}</text>`;
    s += `<text x="${X.toFixed(1)}" y="${(yTop - 8).toFixed(1)}" font-size="10.5" text-anchor="middle" fill="#cc071e" font-weight="600">${ds == null ? "–" : ds[0].toFixed(1)}</text>`;
  }
  s += `<text x="${T.X((T.x0 + T.x1) / 2)}" y="${yb + 28}" font-size="12" fill="#555" text-anchor="middle">${a ? "x" : "y"} [mm]</text>`;
  const zx = T.sz / T.s;                   // what was actually applied: the box can cap it
  s += `<text x="14" y="16" font-size="12" fill="#555">z [mm]${zx > 1.01 ? ", &times;" + zx.toFixed(2) + " vertical" : ""}</text>`;
  svg.innerHTML = s;
  $("ttl").textContent = `Section ${a ? "y" : "x"} = ${stn.toFixed(0)} mm — ${m}`;
  $("st").textContent = `${a ? "y" : "x"} = ${stn.toFixed(0)} mm`;
  drawPlan(a, stn, m);
  $("info").innerHTML = [
    ["module", m], ["cut", `${a ? "y" : "x"} = ${stn.toFixed(0)} mm`],
    ["analytical polylines", nom.length], ["scan polylines", scn.length],
    ["window", `${W[0].toFixed(0)} … ${W[1].toFixed(0)} mm, z ${W[2].toFixed(0)} … ${W[3].toFixed(0)} mm, fixed`],
    ["z exaggeration", (T.sz / T.s).toFixed(2) + "&times;"],
  ].map(([k2, v]) => `<tr><td>${k2}</td><td class="n">${v}</td></tr>`).join("");
}

function drawPlan(a, stn, m) {
  const svg = $("plan"), B = CFG.bounds;      // [xmin, xmax, ymin, ymax]
  const T = frame(svg, B[0], B[1], B[2], B[3], 16);
  // the module from above, carrying the mould-deformation field h_scan - h,
  // with the cutting plane drawn across it
  let s = "";
  if (CFG.maps && CFG.maps[m])
    s += `<image href="data:image/png;base64,${CFG.maps[m]}" x="${T.X(B[0])}" y="${T.Y(B[3])}" `
       + `width="${((B[1]-B[0])*T.s).toFixed(1)}" height="${((B[3]-B[2])*T.s).toFixed(1)}" preserveAspectRatio="none"/>`;
  else
    s += CFG.plan.map(e =>
      `<line x1="${T.X(e[0]).toFixed(1)}" y1="${T.Y(e[1]).toFixed(1)}" x2="${T.X(e[2]).toFixed(1)}" y2="${T.Y(e[3]).toFixed(1)}" stroke="#9a9a96" stroke-width="0.7"/>`).join("");
  s += a
    ? `<line x1="${T.X(B[0])}" y1="${T.Y(stn)}" x2="${T.X(B[1])}" y2="${T.Y(stn)}" stroke="#111" stroke-width="2.4"/>`
      + `<line x1="${T.X(B[0])}" y1="${T.Y(stn)}" x2="${T.X(B[1])}" y2="${T.Y(stn)}" stroke="#fff" stroke-width="0.9" stroke-dasharray="4,3"/>`
    : `<line x1="${T.X(stn)}" y1="${T.Y(B[2])}" x2="${T.X(stn)}" y2="${T.Y(B[3])}" stroke="#111" stroke-width="2.4"/>`
      + `<line x1="${T.X(stn)}" y1="${T.Y(B[2])}" x2="${T.X(stn)}" y2="${T.Y(B[3])}" stroke="#fff" stroke-width="0.9" stroke-dasharray="4,3"/>`;
  s += `<text x="4" y="12" font-size="10" fill="#666">top view, x to the right</text>`;
  svg.innerHTML = s;
  // the colour scale of the field, with ticks, so a colour can be read as mm
  // equal-width bands, the tick under every band edge
  const E = CFG.bands.edges, C = CFG.bands.colors, nb = C.length;
  const fmt = v => (v > 0 ? "+" : v < 0 ? "\u2212" : "") + String(Math.abs(v));
  $("scale").innerHTML =
    `<div class="cbar">` + C.map(c => `<div style="background:${c}"></div>`).join("") + `</div>`
    + `<div class="cticks">`
    + E.map((v, i) => `<span style="left:${(100 * i / nb).toFixed(2)}%">${fmt(v)}</span>`).join("")
    + `</div>&Delta;h = h<sub>scan</sub> &minus; h [mm], blue thinner, red thicker than designed, white within &plusmn;0.5 mm; the same bands for every module`;
}

function resize() {
  const A = CFG.ax[axSel()];
  const sl = $("sl"), was = +sl.value / Math.max(+sl.max, 1);
  sl.max = A.stations.length - 1;
  sl.value = Math.round(was * (A.stations.length - 1)) || A.zero;
  draw();
}
document.querySelectorAll('input[name="ax"]').forEach(r => r.onchange = resize);
$("mods").addEventListener("change", draw);
$("sl").oninput = draw;
$("zex").onchange = draw;
resize();
$("sl").value = CFG.ax[0].zero; draw();
</script></body></html>
"""


def export_explorer(path="Output/scan_explorer.html", step=STEP, eps=EPS,
                    modules=None, nd=1):
    """Write the standalone cross-section explorer and return the HTML.

    ``step`` is the spacing of the station ladder and ``eps`` the polyline
    simplification tolerance, both in mm.
    """
    modules = sp.resolve(modules)
    meshes = {m: sp.get_aligned_mesh(m) for m in modules}
    nom = sp.nominal_mesh
    b = np.vstack([nom.bounds] + [mm.bounds for mm in meshes.values()])
    lo, hi = b[0::2].min(axis=0), b[1::2].max(axis=0)

    cfg = {"modules": modules, "labels": {m: sp.label(m) for m in modules},
           "bounds": [round(float(lo[0]), 1), round(float(hi[0]), 1),
                      round(float(lo[1]), 1), round(float(hi[1]), 1)],
           "plan": _plan_edges(nd=nd),
           "ax": []}
    for axis in (0, 1):
        st = _stations(lo[axis], hi[axis], step)
        entry = {"stations": st,
                 "zero": int(np.argmin(np.abs(np.asarray(st)))),
                 "nominal": [_profile(nom, axis, s, eps, nd) for s in st],
                 "scan": {m: [_profile(meshes[m], axis, s, eps, nd) for s in st]
                          for m in modules}}
        # one window for the whole sweep: the plotted in-plane coordinate is y
        # for a cut at x = const and x for a cut at y = const
        other = 1 - axis
        entry["lim"] = [round(float(lo[other]) - 10.0, 1), round(float(hi[other]) + 10.0, 1),
                        round(float(lo[2]) - 5.0, 1), round(float(hi[2]) + 5.0, 1)]
        # the across-wall thickness at a ladder of marks, the number the static
        # cut figures print, for the analytical geometry and for every scan
        mk = _marks(axis, float(lo[other]), float(hi[other]))
        entry["marks"] = mk
        entry["wall_nom"] = [_wall_row(nom, axis, t, mk) for t in st]
        entry["wall"] = {m: [_wall_row(meshes[m], axis, t, mk) for t in st]
                         for m in modules}
        cfg["ax"].append(entry)

    # the top view shows the mould-deformation field h_scan - h_analytical in shared bands,
    # white at zero, so the cut can be read against where the thickness deviates most
    cfg["maps"], cfg["bands"] = _plan_maps(cfg["bounds"], modules=modules)

    html = TEMPLATE.replace("__CONFIG__", json.dumps(cfg, separators=(",", ":")))
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
    return html


def show_explorer(path="Output/scan_explorer.html", height=760, **kw):
    """Write the page and embed it in the notebook."""
    from IPython.display import HTML
    import html as _html
    import warnings
    page = export_explorer(path, **kw)
    print(f"{len(page)/1e3:.0f} kB written to {path} (open it in a browser for the full page)")
    with warnings.catch_warnings():          # srcdoc is intended here, not an IFrame src
        warnings.simplefilter("ignore", UserWarning)
        return HTML(f'<iframe srcdoc="{_html.escape(page)}" width="100%" height="{height}" '
                    f'style="border:1px solid #e6e5e1"></iframe>')
