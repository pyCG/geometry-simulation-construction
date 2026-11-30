"""The unfolded textile grid (JP ML, Section 'From the mesh to the textile grid'), the common discretisation of the learning.

Cells of s_x x s_y (the roving spacings l_x, l_y), centres at x_i = (i + 1/2) s_x, y_j = (j + 1/2) s_y, i in {-n_x .. n_x - 1},
j in {-n_y .. n_y - 1}: every centre is the crossing of one warp and one weft roving (checked on the data: the roving midpoints
of the pilot lie at (i + 1/2) 12.7 mm in the flat sheet), and both mirrors of the module map the grid onto itself
(cell i <-> cell -1-i, i.e. a flip of the array axis). Arrays are (channels, 2 n_y, 2 n_x): axis -2 is y, axis -1 is x.

Input image (IN_CHANNELS): area fraction mu of the cell on the sheet (4 x 4 sub-points), folded position and normal of the
textile layer at the centre, support and load (any mesh node of the cell on a support line / loaded face), thickness h.
Fields (OUT_CHANNELS) per step: u (mean of the upper and lower face), crack opening w_cr and compressive strain ratio eta_c on
both faces, the largest warp and weft roving strain of the cell and its broken flags.

Transfer: a face field is interpolated linearly on the skin triangles of that face, flattened by unfold.TextileMap (the six-node
faces of the TET10 mesh are stored as four linear sub-triangles, so this is the linear interpolation of the stored skin, not the
quadratic one of the element); a cell centre that falls in no triangle (slit edges) takes its nearest face node. A roving piece
goes to the cell of its flat midpoint (exact, no value is moved). Cells off the sheet (mu = 0) hold zeros and are masked in the loss.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .paths import CACHE, hms

IN_CHANNELS = ("mu", "x", "y", "z", "n_x", "n_y", "n_z", "support", "load", "h")
OUT_CHANNELS = ("u_x", "u_y", "u_z", "w_cr_top", "w_cr_bot", "eta_c_top", "eta_c_bot", "eps_warp", "eps_weft", "broken_warp", "broken_weft")
# sign of every channel under the mirror x -> -x (s_x) and y -> -y (s_y): vector components change sign
IN_SIGN = {"x": np.array([1, -1, 1, 1, -1, 1, 1, 1, 1, 1], float), "y": np.array([1, 1, -1, 1, 1, -1, 1, 1, 1, 1], float)}
OUT_SIGN = {"x": np.array([-1, 1, 1] + [1] * 8, float), "y": np.array([1, -1, 1] + [1] * 8, float)}
GRID_VERSION = "1"


@dataclass(frozen=True)
class Grid:
    s_x: float
    s_y: float
    n_x: int
    n_y: int

    @property
    def shape(self):
        return (2 * self.n_y, 2 * self.n_x)

    def centers(self) -> np.ndarray:
        """(2 n_y, 2 n_x, 2) flat coordinates of the cell centres."""
        x = (np.arange(-self.n_x, self.n_x) + 0.5) * self.s_x
        y = (np.arange(-self.n_y, self.n_y) + 0.5) * self.s_y
        return np.stack(np.meshgrid(x, y, indexing="xy"), axis=-1)

    def cell_of(self, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(row j, column i, inside) of the cells holding the flat points xi (n, 2)."""
        i = np.floor(xi[:, 0] / self.s_x).astype(int) + self.n_x
        j = np.floor(xi[:, 1] / self.s_y).astype(int) + self.n_y
        ok = (i >= 0) & (i < 2 * self.n_x) & (j >= 0) & (j < 2 * self.n_y)
        return j, i, ok

    def key(self) -> str:
        return hashlib.sha256((GRID_VERSION + json.dumps(asdict(self), sort_keys=True)).encode()).hexdigest()[:10]


def campaign_grid(records, levels: int = 3) -> Grid:
    """One grid for every design of the campaign: the largest flat sheet plus one cell, 2 n divisible by 2^levels."""
    s_x = float(records[0][1]["l_x"]); s_y = float(records[0][1]["l_y"])
    hx = max(m["flat_half"][0] for _, m in records); hy = max(m["flat_half"][1] for _, m in records)
    q = 2 ** (levels - 1)
    n_x = int(np.ceil((np.ceil(hx / s_x) + 1) / q) * q); n_y = int(np.ceil((np.ceil(hy / s_y) + 1) / q) * q)
    return Grid(s_x, s_y, n_x, n_y)


def mirror(img: np.ndarray, axis: str, sign: np.ndarray) -> np.ndarray:
    """The mirror s_x or s_y of an image (..., C, H, W): flip of the array axis and sign of the vector channels."""
    ax = -1 if axis == "x" else -2
    return np.flip(img, axis=ax) * sign.reshape((-1, 1, 1))


# -------------------------------------------------------------------------------------------------------- operators
def face_interpolator(xi_nodes: np.ndarray, tris: np.ndarray, pts: np.ndarray, k: int = 16):
    """Linear interpolation from the nodes of flat triangles to the points pts: (idx (n, 3), weights (n, 3), found (n,))."""
    from scipy.spatial import cKDTree
    n = len(pts)
    idx = np.zeros((n, 3), int); wts = np.zeros((n, 3)); found = np.zeros(n, bool)
    if not len(tris):
        return idx, wts, found
    T = xi_nodes[tris]                                                   # (t, 3, 2)
    tree = cKDTree(T.mean(1))
    _, cand = tree.query(pts, k=min(k, len(tris)))
    A = T[cand]                                                          # (n, k, 3, 2)
    v0, v1, p = A[..., 1, :] - A[..., 0, :], A[..., 2, :] - A[..., 0, :], pts[:, None, :] - A[..., 0, :]
    det = v0[..., 0] * v1[..., 1] - v0[..., 1] * v1[..., 0]
    det = np.where(np.abs(det) < 1e-14, np.nan, det)
    l1 = (p[..., 0] * v1[..., 1] - p[..., 1] * v1[..., 0]) / det
    l2 = (v0[..., 0] * p[..., 1] - v0[..., 1] * p[..., 0]) / det
    lam = np.stack([1 - l1 - l2, l1, l2], -1)
    score = np.nan_to_num(lam.min(-1), nan=-np.inf)
    j = score.argmax(1); r = np.arange(n)
    found = score[r, j] >= -1e-6
    idx = tris[cand[r, j]]; wts = lam[r, j]
    return idx, wts, found


def _apply(op, f):
    """Field f (..., n_nodes) through the operator (idx, weights) -> (..., n_points)."""
    idx, w = op
    return (f[..., idx] * w).sum(-1)


@dataclass
class DesignGrid:
    inputs: np.ndarray            # (C_in, H, W)
    fields: np.ndarray            # (n_steps, C_out, H, W)
    theta: np.ndarray
    meta: dict


def build_design_grid(arrays: dict, meta: dict, grid: Grid) -> DesignGrid:
    t0 = time.time()
    tm = meta["textile_map"]; h = float(meta["parameters"]["h"])
    C = grid.centers().reshape(-1, 2)
    H, W = grid.shape
    # mask: area fraction from 4 x 4 sub-points of every cell
    o = (np.arange(4) + 0.5) / 4 - 0.5
    sub = (C[:, None, None, :] + np.stack(np.meshgrid(o * grid.s_x, o * grid.s_y, indexing="xy"), -1)[None]).reshape(-1, 2)
    mu = tm.inside_flat(sub).reshape(len(C), 16).mean(1)
    on = mu > 0
    P, k = tm.to_folded(C)
    nrm = tm.normals(k, C)
    inp = np.zeros((len(IN_CHANNELS), len(C)))
    inp[0] = mu
    inp[1:4] = (P * on[:, None]).T
    inp[4:7] = (nrm * on[:, None]).T
    for ch, flag in ((7, arrays["support"]), (8, arrays["load"])):
        j, i, ok = grid.cell_of(arrays["xi"][flag].astype(float))
        img = np.zeros(grid.shape); img[j[ok], i[ok]] = 1.0
        inp[ch] = img.ravel()
    inp[9] = h * on
    # faces: the skin triangles whose nodes all lie on the upper (lower) face, flattened
    sk = arrays["skin"]; zs = arrays["zeta"][sk].astype(float); xs = arrays["xi"][sk].astype(float)
    tris = arrays["skin_tris"]
    n_st = arrays["u"].shape[0]
    out = np.zeros((n_st, len(OUT_CHANNELS), len(C)), np.float32)
    stats = {}
    vals = {}
    for side, sgn in (("top", 1.0), ("bot", -1.0)):
        on_face = np.abs(zs - sgn * 0.5 * h) < 0.02 * h
        ft = tris[on_face[tris].all(1)]
        idx, w, found = face_interpolator(xs, ft, C[on])
        miss = ~found
        if miss.any():                                                   # slit edges: the nearest node of the face
            from scipy.spatial import cKDTree
            nodes = np.flatnonzero(on_face)
            _, nn = cKDTree(xs[nodes]).query(C[on][miss])
            idx[miss] = nodes[nn][:, None]; w[miss] = np.array([1.0, 0.0, 0.0])
        stats[side] = dict(triangles=int(len(ft)), cells=int(on.sum()), nearest_fallback=int(miss.sum()))
        op = (idx, w)
        vals[side] = dict(u=np.stack([_apply(op, arrays["u"][..., c]) for c in range(3)], 1),
                          w_cr=_apply(op, arrays["w_cr"]), eta_c=_apply(op, arrays["eta_c"]), op=op)
    out[:, 0:3, on] = 0.5 * (vals["top"]["u"] + vals["bot"]["u"])
    out[:, 3, on] = vals["top"]["w_cr"]; out[:, 4, on] = vals["bot"]["w_cr"]
    out[:, 5, on] = vals["top"]["eta_c"]; out[:, 6, on] = vals["bot"]["eta_c"]
    # rovings: each piece to the cell of its flat midpoint; largest strain and any rupture per direction
    j, i, ok = grid.cell_of(arrays["xi_rov"].astype(float))
    cell = (j * grid.shape[1] + i)
    for d, (ce, cb) in ((1, (7, 9)), (0, (8, 10))):                     # warp = 1, weft = 0
        sel = ok & (arrays["warp"] == d)
        c_id = cell[sel]
        eps = arrays["eps"][:, sel].astype(np.float32); br = arrays["broken"][:, sel].astype(np.float32)
        E = np.full((n_st, len(C)), -np.inf, np.float32); B = np.zeros((n_st, len(C)), np.float32)
        np.maximum.at(E.T, c_id, eps.T); np.maximum.at(B.T, c_id, br.T)
        out[:, ce] = np.where(np.isfinite(E), E, 0.0); out[:, cb] = B
    stats["roving_cells"] = int(len(np.unique(cell[ok]))); stats["rovings_off_grid"] = int((~ok).sum())
    stats["seconds"] = time.time() - t0
    return DesignGrid(inputs=inp.reshape(len(IN_CHANNELS), H, W).astype(np.float32), fields=out.reshape(n_st, len(OUT_CHANNELS), H, W),
                      theta=arrays["theta"].astype(np.float32), meta=dict(uid=meta["uid"], **stats))


def load_design_grid(arrays: dict, meta: dict, grid: Grid, recalculate: bool = False, cache: Path = CACHE, log=print) -> DesignGrid:
    f = Path(cache) / meta["run"] / f"grid_{meta['uid']}_{grid.key()}_{meta['stamp']}.npz"
    if f.exists() and not recalculate:
        z = np.load(f, allow_pickle=False)
        return DesignGrid(z["inputs"], z["fields"], z["theta"], json.loads(str(z["meta"])))
    g = build_design_grid(arrays, meta, grid)
    np.savez_compressed(f, inputs=g.inputs, fields=g.fields, theta=g.theta, meta=json.dumps(g.meta))
    log(f"  grid {meta['uid']}: {grid.shape[0]} x {grid.shape[1]} cells, {g.meta['top']['cells']} on the sheet, "
        f"nearest-node fallback top/bottom {g.meta['top']['nearest_fallback']}/{g.meta['bot']['nearest_fallback']}, {hms(g.meta['seconds'])}")
    return g
