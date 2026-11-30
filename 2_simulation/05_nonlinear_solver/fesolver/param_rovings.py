"""The roving pieces of the base design, frozen, for the designs p of the fixed-topology mesh X(p) (fesolver/param_mesh.py;
design sensitivities, user 29 Nov 2026: "use it").

Why: on the swept Hex20/Hex27 mesh the rovings are cut where they cross a face of the mesh (hex_embed.host_pieces, "host"
pieces: both ends of a piece in one element). A design p lays its own roving grid (fixed spacing l_x, l_y), so a roving can come
or go, and the cut points move by sampling and bisection: the piece count and the hosts jump between neighbouring designs (8806
against 8813 pieces of the same case on two machines, 28 Nov 2026). A finite difference of the response over p would see that
noise, not the derivative.

How, in plain words
  freeze(nodes0, hexes, bars0, step, quadratic) cuts the base rovings once (host_pieces at p0) and keeps every piece: its host
  element e, the shape-function rows W0 = N(xi_0) and W1 = N(xi_1) of its two ends, its area and warp/weft. For the mesh X(p) of
  the same connectivity each end moves as the mesh moves at its xi:
      x_0(p) = x_0(p0) + W0 . (X(p) - X(p0))[nodes of e]         (and x_1 alike with W1)
  so the piece count, the hosts and the local coordinates stay; only the direction t and the length L of every piece follow p.
  The end itself is written through its base position (not as W0 . X(p)): a piece end of the package's grid that lies outside the
  solid (the grid cuts the corners at the ridges) is tied at the nearest face (clipped xi), and x_0(p0) keeps it where it was.
  At p0 (X(p) = X(p0) bit for bit) pieces_at returns the base output of host_pieces unchanged: the base run is the run of before.
  The textile follows the mesh: the node planes of the tailored mesh are the textile layers as fractions of h, so a piece stays on
  its layer when h changes; its spacing scales with the plan (it is not re-laid at l_x, l_y)."""
from __future__ import annotations

import numpy as np


class Frozen:
    """The base pieces of host_pieces and what moves them with the mesh."""

    def __init__(self, nodes0, hexes, out, step, quadratic):
        t, L, A, S, D, info = out
        self.nodes0 = np.asarray(nodes0, float).copy()
        self.hexes = np.asarray(hexes).copy()
        self.step, self.quadratic = float(step), bool(quadratic)
        self.t, self.L, self.A = np.asarray(t, float), np.asarray(L, float), np.asarray(A, float)
        self.S, self.D = np.asarray(S, float), np.asarray(D)
        self.info = dict(info)                                    # a copy: Reinforcement pops "mid", "weft", "w0" from the one it gets
        self.W0 = np.asarray(info["w0"], float)
        self.W1 = self.W0 + self.S
        mid = np.asarray(info["mid"], float)
        self.x0 = mid - 0.5 * self.L[:, None] * self.t          # the base ends as host_pieces placed them
        self.x1 = mid + 0.5 * self.L[:, None] * self.t
        self.nodes_of = self.D // 3                               # (P, nn) the nodes of every host element
        self.out0 = (t, L, A, S, D)

    @property
    def n_pieces(self):
        return len(self.L)

    def ends_at(self, nodes):
        """(x_0, x_1) (P, 3) of every piece on the mesh with the node positions ``nodes``."""
        dX = np.asarray(nodes, float) - self.nodes0
        dU = dX[self.nodes_of]                                    # (P, nn, 3)
        return self.x0 + np.einsum("pa,pai->pi", self.W0, dU), self.x1 + np.einsum("pa,pai->pi", self.W1, dU)

    def pieces_at(self, nodes, hexes, step, quadratic):
        """What host_pieces returns, for the mesh ``nodes`` of the frozen connectivity."""
        if not np.array_equal(np.asarray(hexes), self.hexes):
            raise ValueError("param_rovings: the mesh is not the frozen connectivity (element array differs)")
        if float(step) != self.step or bool(quadratic) != self.quadratic:
            raise ValueError(f"param_rovings: frozen with step {self.step}, quadratic {self.quadratic}; asked {step}, {quadratic}")
        nodes = np.asarray(nodes, float)
        if nodes.shape == self.nodes0.shape and np.array_equal(nodes, self.nodes0):
            return (*self.out0, dict(self.info))                  # p0: the free embedding itself (a fresh info: Reinforcement pops from it)
        x0, x1 = self.ends_at(nodes)
        d = x1 - x0
        L = np.linalg.norm(d, axis=1)
        t = d / L[:, None]
        info = dict(self.info, mid=0.5 * (x0 + x1), weft=np.asarray(self.info["weft"]).copy(), w0=self.W0.copy(),
                    frozen=True, piece_min=float(L.min()), piece_mean=float(L.mean()))
        return t, L, self.A.copy(), self.S.copy(), self.D.copy(), info


def freeze(nodes0, hexes, bars0, step, quadratic=True):
    """Cut the base rovings ``bars0`` on the base mesh once (hex_embed.host_pieces) and keep the pieces (Frozen)."""
    from .hex_embed import host_pieces
    out = host_pieces(np.asarray(nodes0, float), np.asarray(hexes), list(bars0), float(step), quadratic=bool(quadratic))
    return Frozen(nodes0, hexes, out, step, quadratic)


__all__ = ["Frozen", "freeze"]
