"""Mesh and boundary-condition drawings for the Cementitious2 notebook: the
surface triangulation in light grey, the fixed nodes as red triangles, the
nodes with a prescribed displacement as blue dots with arrows in the load
direction, the rovings as thin orange lines and the monitor point as a black
circle.  Matplotlib 3-D, equal aspect."""
from __future__ import annotations

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection


def _equal(ax, X, z_exag=1.0):
    lo, hi = X.min(0), X.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    span = np.maximum(hi - lo, 1e-9) * np.array([1.0, 1.0, z_exag])
    try:
        ax.set_box_aspect(span / span.max())
    except Exception:
        pass


def plot_mesh_bc(ax, nodes, surf_tris, fixed=None, prescribed=None, load_dir=(0, 0, -1), bars=None,
                 monitor=None, arrow=None, title="", elev=25, azim=-60, edge_lw=0.15, z_exag=1.0, alpha=0.95):
    """Draw the mesh surface and the boundary conditions on a 3-D axis.
    ``z_exag`` stretches the vertical axis of a thin plate so its thickness,
    supports and load show; ``alpha`` < 1 lets the rovings inside show through."""
    X = np.asarray(nodes, float); T = np.asarray(surf_tris, int)
    ax.add_collection3d(Poly3DCollection(X[T], facecolor="#d9d9d9", edgecolor="#777777", linewidths=edge_lw, alpha=alpha))
    if bars is not None and len(bars):
        segs = [np.asarray(b, float)[:2] for b in bars]
        ax.add_collection3d(Line3DCollection(segs, colors="#e6873c", linewidths=0.9, alpha=0.95, label="rovings"))
    if fixed is not None and len(fixed):
        F = X[np.asarray(fixed, int)]
        ax.scatter(F[:, 0], F[:, 1], F[:, 2], marker="^", s=40, c="#c62828", depthshade=False, label="fixed (support)", zorder=5)
    if prescribed is not None and len(prescribed):
        Pn = X[np.asarray(prescribed, int)]
        ax.scatter(Pn[:, 0], Pn[:, 1], Pn[:, 2], marker="o", s=18, c="#1565c0", depthshade=False, label="prescribed displacement", zorder=5)
        d = np.asarray(load_dir, float); d = d / np.linalg.norm(d)
        L = arrow if arrow is not None else 0.12 * (X.max(0) - X.min(0)).max()
        k = max(1, len(Pn) // 25)                                   # a readable number of arrows
        ax.quiver(Pn[::k, 0] - L * d[0], Pn[::k, 1] - L * d[1], Pn[::k, 2] - L * d[2],
                  np.full(len(Pn[::k]), L * d[0]), np.full(len(Pn[::k]), L * d[1]), np.full(len(Pn[::k]), L * d[2]),
                  color="#1565c0", arrow_length_ratio=0.3, linewidth=1.4)
    if monitor is not None:
        mnode = X[int(monitor)] if np.ndim(monitor) == 0 else np.asarray(monitor, float)
        ax.scatter([mnode[0]], [mnode[1]], [mnode[2]], marker="o", s=50, facecolors="white", edgecolors="black", linewidths=1.2,
                   depthshade=False, label="monitor (deflection)", zorder=6)
    _equal(ax, X, z_exag)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def box_surface_tris(nodes, tets):
    """Boundary triangles (corner nodes) of a tet mesh: the faces that belong to one tet only."""
    tets = np.asarray(tets)[:, :4]
    faces = np.vstack([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    key = np.sort(faces, axis=1)
    _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[idx[cnt == 1]]
