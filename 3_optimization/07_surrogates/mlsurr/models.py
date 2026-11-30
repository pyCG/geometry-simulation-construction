"""The two networks.

GraphNet (L2): encode-process-decode message passing on the mesh graph (Pfaff et al. 2021, MeshGraphNets; Battaglia et al.
2018 for the global attribute). Encoders lift node and edge features to a latent width d; each of L processor blocks updates
    e_ij <- e_ij + MLP_e([e_ij, h_i, h_j, g]),   h_i <- h_i + MLP_n([h_i, sum_j e_ji, g]),   g <- g + MLP_g([g, mean_i h_i])
with residual connections and LayerNorm; g is a global latent started from the design vector theta. The global latent gives every
node the state of the whole module in one step, which L local steps on a mesh of ~20k nodes (receptive field ~L element edges)
do not. Decoders: skin-node fields (u, w_cr, eta_c), roving fields (eps, broken logit), and the path head from
[g, mean h, max h]: F on the common w axis (/F_ref), the logit of 'the run still holds at w', log F_max, log w_peak.
It is not mirror-equivariant (absolute positions are node features); edge features are relative positions.

NemoGraphNet (L2, second backend, behind a switch): the same task with the processor of NVIDIA PhysicsNeMo
(physicsnemo.models.meshgraphnet.MeshGraphNet, the reference implementation of Pfaff et al. 2021). Its block is
    e_ij <- e_ij + MLP_e([e_ij, h_i, h_j]),   h_i <- h_i + MLP_n([h_i, sum_j e_ji])
so it has no global latent g: the design vector reaches the nodes only as a node feature, and a node learns about the rest of
the module only through L local steps. The heads are the ones of GraphNet (the path head reads [MLP(theta), mean h, max h]),
and the constructor, the forward call and the output are the same, so the training code does not change.
graphnet(backend, ...) builds either one; "own" stays the default. PhysicsNeMo needs torch_geometric and torch_scatter
(cluster/env_claix.sh installs them); without them the switch raises an error that says so.

UNet (L3, JP ML): convolutional encoder-decoder on the unfolded grid (Ronneberger et al. 2015), 3 levels, two 3x3 convolutions
per level, 2x2 mean pooling, nearest upsampling, skip connections, SiLU, residual pairs; the design vector and nothing else
enters by FiLM (Perez et al. 2018) on every decoder level. Heads: 1x1 field head; path head from the mu-weighted mean of the
decoder features and the bottleneck; mechanism head F_m = softplus(MLP_m) for m in (R, H, C), F_max = softmin_T, pi_m =
softmax(-F_m / T) (JP ML eqs. fm, softmin, pim), T trained. Not in this milestone: the slit-aware connectivity omega of the
convolution, the group convolution, the slice attention block, conditioning on the load-path coordinate lambda.

Mirror equivariance (UNet only): sym_forward averages the network over the group G = {e, s_x, s_y, s_x s_y},
    N^G(X) = 1/4 sum_g g^-1 N(g X),
exact for the fields (equivariant) and the scalars (invariant), at four times the cost (JP ML eq. symmetrize). This is the
group average, not the group convolution of the paper: the filters themselves are not constrained.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grid import IN_SIGN, OUT_SIGN


def mlp(i, o, hidden=64, layers=2, norm=True):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.SiLU()]; d = hidden
    mods.append(nn.Linear(d, o))
    if norm:
        mods.append(nn.LayerNorm(o))
    return nn.Sequential(*mods)


# ------------------------------------------------------------------------------------------------------------ graph network
class GraphNet(nn.Module):
    def __init__(self, n_node_in, n_edge_in, n_theta, n_w, d=48, layers=6, n_node_out=5, n_rov_out=2):
        super().__init__()
        self.enc_n = mlp(n_node_in + n_theta, d, d); self.enc_e = mlp(n_edge_in, d, d); self.enc_g = mlp(n_theta, d, d)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleDict(dict(e=mlp(4 * d, d, d), n=mlp(3 * d, d, d), g=mlp(2 * d, d, d))))
        self.dec_node = mlp(d, n_node_out, d, norm=False)
        self.dec_rov = mlp(d, n_rov_out, d, norm=False)
        self.dec_path = mlp(3 * d, 2 * n_w + 2, 2 * d, norm=False)
        self.n_w = n_w

    def forward(self, x, edges, edge_attr, theta, n_mesh):
        snd, rcv = edges
        h = self.enc_n(torch.cat([x, theta.expand(len(x), -1)], 1))
        e = self.enc_e(edge_attr)
        g = self.enc_g(theta)                                               # (1, d)
        for b in self.blocks:
            e = e + b["e"](torch.cat([e, h[snd], h[rcv], g.expand(len(e), -1)], 1))
            agg = torch.zeros_like(h).index_add_(0, rcv, e)
            h = h + b["n"](torch.cat([h, agg, g.expand(len(h), -1)], 1))
            g = g + b["g"](torch.cat([g, h.mean(0, keepdim=True)], 1))
        hm = h[:n_mesh]
        p = self.dec_path(torch.cat([g, hm.mean(0, keepdim=True), hm.max(0, keepdim=True).values], 1))[0]
        return dict(node=self.dec_node(hm), rov=self.dec_rov(h[n_mesh:]), curve=p[: self.n_w], valid=p[self.n_w: 2 * self.n_w],
                    logF=p[2 * self.n_w], logw=p[2 * self.n_w + 1])


class NemoGraphNet(nn.Module):
    """GraphNet with the encode-process-decode core of NVIDIA PhysicsNeMo (same arguments, same output)."""

    def __init__(self, n_node_in, n_edge_in, n_theta, n_w, d=48, layers=6, n_node_out=5, n_rov_out=2):
        super().__init__()
        try:
            from physicsnemo.models.meshgraphnet import MeshGraphNet
            from torch_geometric.data import Data
        except ImportError as err:
            raise ImportError("the graph-network backend 'physicsnemo' needs nvidia-physicsnemo, torch_geometric and torch_scatter "
                              "(07_surrogates/cluster/env_claix.sh installs them on CLAIX); the backend 'own' needs none of them") from err
        self._Data = Data
        self.core = MeshGraphNet(input_dim_nodes=n_node_in + n_theta, input_dim_edges=n_edge_in, output_dim=d, processor_size=layers,
                                 mlp_activation_fn="silu", hidden_dim_processor=d, hidden_dim_node_encoder=d, hidden_dim_edge_encoder=d,
                                 hidden_dim_node_decoder=d, aggregation="sum")
        self.enc_g = mlp(n_theta, d, d)
        self.dec_node = mlp(d, n_node_out, d, norm=False)
        self.dec_rov = mlp(d, n_rov_out, d, norm=False)
        self.dec_path = mlp(3 * d, 2 * n_w + 2, 2 * d, norm=False)
        self.n_w = n_w

    def forward(self, x, edges, edge_attr, theta, n_mesh):
        graph = self._Data(edge_index=edges, num_nodes=len(x))             # edges = (sender, receiver): messages flow to the receiver
        h = self.core(torch.cat([x, theta.expand(len(x), -1)], 1), edge_attr, graph)
        hm = h[:n_mesh]
        p = self.dec_path(torch.cat([self.enc_g(theta), hm.mean(0, keepdim=True), hm.max(0, keepdim=True).values], 1))[0]
        return dict(node=self.dec_node(hm), rov=self.dec_rov(h[n_mesh:]), curve=p[: self.n_w], valid=p[self.n_w: 2 * self.n_w],
                    logF=p[2 * self.n_w], logw=p[2 * self.n_w + 1])


GN_BACKENDS = dict(own=GraphNet, physicsnemo=NemoGraphNet)


def graphnet(backend: str = "own", *args, **kw) -> nn.Module:
    """The graph network of one backend: "own" (GraphNet, the default) or "physicsnemo" (NemoGraphNet)."""
    if backend not in GN_BACKENDS:
        raise ValueError(f"graph-network backend {backend!r}: choose one of {sorted(GN_BACKENDS)}")
    return GN_BACKENDS[backend](*args, **kw)


# ------------------------------------------------------------------------------------------------------------ U-Net
class ConvPair(nn.Module):
    """Two 3x3 convolutions with SiLU and a residual (1x1 projection when the width changes), FiLM after the first."""

    def __init__(self, i, o):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, padding=1); self.c2 = nn.Conv2d(o, o, 3, padding=1)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()
        self.norm = nn.GroupNorm(min(8, o), o)

    def forward(self, x, film=None):
        y = F.silu(self.norm(self.c1(x)))
        if film is not None:
            s, t = film
            y = (1 + s[..., None, None]) * y + t[..., None, None]
        return self.skip(x) + self.c2(y)


class UNet(nn.Module):
    MECH = ("R", "H", "C")                    # roving rupture, hinge, crushing (JP ML eq. min-mech)

    def __init__(self, c_in, c_out, n_theta, n_w, base=16, levels=3):
        super().__init__()
        ch = [base * 2 ** k for k in range(levels + 1)]
        self.inp = nn.Conv2d(c_in, ch[0], 3, padding=1)
        self.enc = nn.ModuleList([ConvPair(ch[k], ch[k]) for k in range(levels)])
        self.down = nn.ModuleList([nn.Conv2d(ch[k], ch[k + 1], 1) for k in range(levels)])
        self.mid = ConvPair(ch[levels], ch[levels])
        self.dec = nn.ModuleList([ConvPair(2 * ch[k], ch[k]) for k in reversed(range(levels))])
        self.up = nn.ModuleList([nn.Conv2d(ch[k + 1], ch[k], 1) for k in reversed(range(levels))])
        self.film = nn.ModuleList([mlp(n_theta, 2 * ch[k], 32, norm=False) for k in reversed(range(levels))])
        self.film_mid = mlp(n_theta, 2 * ch[levels], 32, norm=False)
        self.head = nn.Conv2d(ch[0], c_out, 1)
        d = ch[0] + ch[levels] + n_theta
        self.path = mlp(d, 2 * n_w + 1, 64, norm=False)
        self.mech = mlp(d, 3, 64, norm=False)
        self.t_raw = nn.Parameter(torch.tensor(math.log(math.e ** 0.05 - 1)))   # T = softplus(t_raw), starts at 0.05 F_ref
        self.n_w, self.levels = n_w, levels

    @staticmethod
    def _film(m, theta, c):
        p = m(theta)
        return p[:, :c], p[:, c:]

    def forward(self, x, theta):
        mu = x[:, :1]
        y = self.inp(x)
        skips = []
        for k in range(self.levels):
            y = self.enc[k](y); skips.append(y)
            y = self.down[k](F.avg_pool2d(y, 2))
        c = y.shape[1]
        y = self.mid(y, self._film(self.film_mid, theta, c))
        bott = y.mean((2, 3))
        for j, k in enumerate(reversed(range(self.levels))):
            y = self.up[j](F.interpolate(y, scale_factor=2, mode="nearest"))
            y = self.dec[j](torch.cat([y, skips[k]], 1), self._film(self.film[j], theta, y.shape[1]))
        pooled = (y * mu).sum((2, 3)) / mu.sum((2, 3)).clamp_min(1e-6)
        z = torch.cat([pooled, bott, theta], 1)
        p = self.path(z)
        Fm = F.softplus(self.mech(z))                                       # (B, 3) mechanism capacities / F_ref
        T = F.softplus(self.t_raw) + 1e-4
        Fmax = -T * torch.logsumexp(-Fm / T, 1)                             # smooth minimum
        pi = torch.softmax(-Fm / T, 1)
        return dict(field=self.head(y), curve=p[:, : self.n_w], valid=p[:, self.n_w: 2 * self.n_w], logw=p[:, 2 * self.n_w],
                    Fmax=Fmax, Fm=Fm, pi=pi, T=T.expand(len(x)))


def _g(x, sx, sy, sign_x, sign_y):
    if sx:
        x = torch.flip(x, (-1,)) * sign_x.view(1, -1, 1, 1)
    if sy:
        x = torch.flip(x, (-2,)) * sign_y.view(1, -1, 1, 1)
    return x


def sym_forward(net: UNet, x, theta):
    """Group average over the two mirrors: fields equivariant, scalars invariant, exactly."""
    dev = x.device
    isx, isy = (torch.as_tensor(IN_SIGN[a], dtype=x.dtype, device=dev) for a in ("x", "y"))
    osx, osy = (torch.as_tensor(OUT_SIGN[a], dtype=x.dtype, device=dev) for a in ("x", "y"))
    acc = None
    for sx in (False, True):
        for sy in (False, True):
            o = net(_g(x, sx, sy, isx, isy), theta)
            o = dict(o, field=_g(o["field"], sx, sy, osx, osy))             # g^-1 = g for a mirror
            acc = o if acc is None else {k: acc[k] + o[k] for k in acc}
    return {k: v / 4 for k, v in acc.items()}


def symmetrize_labels(Y: torch.Tensor) -> torch.Tensor:
    """Y^G = 1/4 sum_g g^-1 Y (JP ML eq. symlabel), for a batch of field images (B, C_out, H, W)."""
    osx, osy = (torch.as_tensor(OUT_SIGN[a], dtype=Y.dtype, device=Y.device) for a in ("x", "y"))
    return sum(_g(Y, sx, sy, osx, osy) for sx in (False, True) for sy in (False, True)) / 4
