"""Interactive HTML views of a specimen for the Cementitious2 notebook (plotly):
the mesh surface at true scale (rotate, zoom, hover), its element edges, the
rovings, the supports (red), the nodes with a prescribed displacement (blue, with
cones in the load direction), support lines, a monitor point, and dimension
lines with their values in mm.  One self-contained HTML per specimen; the
plotly library is written once next to them (``plotly.min.js``)."""
from __future__ import annotations

from pathlib import Path
import numpy as np


def _edges(tris):
    T = np.asarray(tris, int)[:, :3]
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return e


def _segments_trace(go, segs, color, width, name, dash=None, opacity=1.0, showlegend=True):
    xs, ys, zs = [], [], []
    for a, b in segs:
        xs += [a[0], b[0], None]; ys += [a[1], b[1], None]; zs += [a[2], b[2], None]
    line = dict(color=color, width=width)
    if dash:
        line["dash"] = dash
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=line, name=name, opacity=opacity,
                        hoverinfo="skip", showlegend=showlegend)


def dimension(p0, p1, text, offset=(0, 0, 0)):
    """A dimension line from p0 to p1 with its label (dict for ``dims``)."""
    return dict(p0=np.asarray(p0, float) + np.asarray(offset, float), p1=np.asarray(p1, float) + np.asarray(offset, float), text=text)


def specimen_html(path, nodes, tris, fixed=None, prescribed=None, load_dir=(0, 0, -1), bars=None, monitor=None,
                  support_lines=None, dims=None, title="", arrow=None, opacity=0.5, edges=True, camera=None,
                  band_outline=None, return_fig=False):
    """Write the interactive view to ``path``.  ``nodes`` (N,3) mm, ``tris``
    (M,3) corner indices of the surface, ``fixed``/``prescribed`` node indices,
    ``bars`` list of (p0, p1[, ...]) roving pieces, ``support_lines`` list of
    (a, b) points, ``dims`` list of :func:`dimension`, ``band_outline`` list of
    closed polylines (points) drawn in blue."""
    import plotly.graph_objects as go
    X = np.asarray(nodes, float); T = np.asarray(tris, int)[:, :3]
    traces = [go.Mesh3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], i=T[:, 0], j=T[:, 1], k=T[:, 2],
                        color="#c9c9c9", opacity=opacity, flatshading=True, name="concrete", showlegend=True,
                        hoverinfo="skip", lighting=dict(ambient=0.6, diffuse=0.6, specular=0.05))]
    if edges:
        E = _edges(T)
        traces.append(_segments_trace(go, [(X[a], X[b]) for a, b in E], "#6d6d6d", 1, "mesh edges", opacity=0.6))
    if bars is not None and len(bars):
        traces.append(_segments_trace(go, [(np.asarray(b[0], float), np.asarray(b[1], float)) for b in bars], "#e6873c", 3, "rovings"))
    if support_lines:
        traces.append(_segments_trace(go, [(np.asarray(a, float), np.asarray(b, float)) for a, b in support_lines], "#c62828", 7, "support lines (u = 0)"))
    if fixed is not None and len(fixed):
        F = X[np.asarray(fixed, int)]
        traces.append(go.Scatter3d(x=F[:, 0], y=F[:, 1], z=F[:, 2], mode="markers", name="fixed nodes (supports)",
                                   marker=dict(size=4, color="#c62828", symbol="diamond"),
                                   hovertemplate="fixed node<br>x=%{x:.1f} y=%{y:.1f} z=%{z:.1f} mm<extra></extra>"))
    if prescribed is not None and len(prescribed):
        Pn = X[np.asarray(prescribed, int)]
        d = np.asarray(load_dir, float); d = d / np.linalg.norm(d)
        L = arrow if arrow is not None else 0.08 * (X.max(0) - X.min(0)).max()
        traces.append(go.Scatter3d(x=Pn[:, 0], y=Pn[:, 1], z=Pn[:, 2], mode="markers", name="prescribed displacement",
                                   marker=dict(size=3.5, color="#1565c0"),
                                   hovertemplate="prescribed node<br>x=%{x:.1f} y=%{y:.1f} z=%{z:.1f} mm<extra></extra>"))
        k = max(1, len(Pn) // 40)
        Pa = Pn[::k]
        traces.append(go.Cone(x=Pa[:, 0] - L * d[0], y=Pa[:, 1] - L * d[1], z=Pa[:, 2] - L * d[2],
                              u=np.full(len(Pa), d[0]), v=np.full(len(Pa), d[1]), w=np.full(len(Pa), d[2]),
                              sizemode="absolute", sizeref=0.6 * L, anchor="tail", colorscale=[[0, "#1565c0"], [1, "#1565c0"]],
                              showscale=False, name="load direction", showlegend=True, hoverinfo="skip"))
    if band_outline:
        traces.append(_segments_trace(go, [(np.asarray(p[i], float), np.asarray(p[(i + 1) % len(p)], float))
                                           for p in band_outline for i in range(len(p))], "#1565c0", 5, "load band"))
    if monitor is not None:
        m = X[int(monitor)] if np.ndim(monitor) == 0 else np.asarray(monitor, float)
        traces.append(go.Scatter3d(x=[m[0]], y=[m[1]], z=[m[2]], mode="markers", name="monitor (deflection)",
                                   marker=dict(size=7, color="white", line=dict(color="black", width=2)),
                                   hovertemplate="monitor<br>x=%{x:.1f} y=%{y:.1f} z=%{z:.1f} mm<extra></extra>"))
    if dims:
        segs, tx, ty, tz, tt = [], [], [], [], []
        for dm in dims:
            p0, p1 = dm["p0"], dm["p1"]
            segs.append((p0, p1))
            n_ = p1 - p0; L_ = np.linalg.norm(n_)
            if L_ > 0:                                               # end ticks
                t_ = n_ / L_; perp = np.cross(t_, [0, 0, 1]);
                if np.linalg.norm(perp) < 1e-9:
                    perp = np.cross(t_, [0, 1, 0])
                perp = perp / np.linalg.norm(perp) * 0.02 * max(L_, 50)
                segs += [(p0 - perp, p0 + perp), (p1 - perp, p1 + perp)]
            mid = 0.5 * (p0 + p1)
            tx.append(mid[0]); ty.append(mid[1]); tz.append(mid[2]); tt.append(dm["text"])
        traces.append(_segments_trace(go, segs, "#222222", 2, "dimensions", showlegend=True))
        traces.append(go.Scatter3d(x=tx, y=ty, z=tz, mode="text", text=tt, textfont=dict(size=12, color="#111111"),
                                   name="dimension values", hoverinfo="skip", showlegend=False))
    fig = go.Figure(traces)
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=14)), margin=dict(l=0, r=0, t=40, b=0),
                      legend=dict(x=0.01, y=0.98, bgcolor="rgba(255,255,255,0.8)", font=dict(size=11)),
                      scene=dict(aspectmode="data", xaxis_title="x [mm]", yaxis_title="y [mm]", zaxis_title="z [mm]",
                                 xaxis=dict(backgroundcolor="white", gridcolor="#e5e5e5"), yaxis=dict(backgroundcolor="white", gridcolor="#e5e5e5"),
                                 zaxis=dict(backgroundcolor="white", gridcolor="#e5e5e5"),
                                 camera=camera or dict(eye=dict(x=1.4, y=-1.6, z=0.9))),
                      paper_bgcolor="white")
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="directory", full_html=True)
    if return_fig:
        fig.update_layout(height=560)
        return path, fig
    return path


def box_surface(lx, ly, lz, origin=(0, 0, 0)):
    """Nodes and triangles of a box surface for a schematic specimen."""
    o = np.asarray(origin, float)
    c = np.array([[0, 0, 0], [lx, 0, 0], [lx, ly, 0], [0, ly, 0], [0, 0, lz], [lx, 0, lz], [lx, ly, lz], [0, ly, lz]], float) + o
    faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    tris = []
    for a, b, c_, d in faces:
        tris += [[a, b, c_], [a, c_, d]]
    return c, np.array(tris)
