"""The networks: output shapes, exact mirror equivariance of the group-averaged U-Net, one-batch overfit of both networks."""
import numpy as np
import torch

from mlsurr import grid as gr
from mlsurr.models import GraphNet, UNet, _g, sym_forward, symmetrize_labels

C_IN, C_OUT, N_TH, N_W = len(gr.IN_CHANNELS), len(gr.OUT_CHANNELS), 6, 20


def _signs():
    return [torch.as_tensor(s, dtype=torch.float32) for s in (gr.IN_SIGN["x"], gr.IN_SIGN["y"], gr.OUT_SIGN["x"], gr.OUT_SIGN["y"])]


def test_unet_shapes():
    net = UNet(C_IN, C_OUT, N_TH, N_W, base=8)
    x = torch.rand(2, C_IN, 32, 24); x[:, 0] = 1.0
    o = net(x, torch.rand(2, N_TH))
    assert o["field"].shape == (2, C_OUT, 32, 24) and o["curve"].shape == (2, N_W) and o["valid"].shape == (2, N_W)
    assert o["Fmax"].shape == (2,) and o["pi"].shape == (2, 3)
    assert torch.allclose(o["pi"].sum(1), torch.ones(2))
    assert torch.all(o["Fmax"] <= o["Fm"].min(1).values + 1e-6)         # the smooth minimum lies below every mechanism
    assert torch.all(o["Fmax"] >= o["Fm"].min(1).values - o["T"] * np.log(3) - 1e-6)


def test_unet_group_average_is_equivariant():
    torch.manual_seed(0)
    net = UNet(C_IN, C_OUT, N_TH, N_W, base=8).eval()
    x = torch.randn(1, C_IN, 32, 24); th = torch.rand(1, N_TH)
    isx, isy, osx, osy = _signs()
    with torch.no_grad():
        o = sym_forward(net, x, th)
        for sx, sy in ((True, False), (False, True), (True, True)):
            og = sym_forward(net, _g(x, sx, sy, isx, isy), th)
            assert torch.allclose(og["field"], _g(o["field"], sx, sy, osx, osy), atol=1e-5)     # fields equivariant
            assert torch.allclose(og["Fmax"], o["Fmax"], atol=1e-6)                             # capacity invariant
            assert torch.allclose(og["curve"], o["curve"], atol=1e-5)
        plain = net(x, th); pg = net(_g(x, True, False, isx, isy), th)
        assert not torch.allclose(pg["field"], _g(plain["field"], True, False, osx, osy), atol=1e-5)   # the plain net is not


def test_symmetrized_labels_are_invariant():
    Y = torch.randn(2, C_OUT, 16, 8)
    YG = symmetrize_labels(Y)
    _, _, osx, osy = _signs()
    assert torch.allclose(_g(YG, True, False, osx, osy), YG, atol=1e-6) and torch.allclose(_g(YG, False, True, osx, osy), YG, atol=1e-6)


def _toy_graph(n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 10, generator=g)
    i = torch.arange(n - 1)
    e = torch.stack([torch.cat([i, i + 1]), torch.cat([i + 1, i])])
    ea = torch.rand(e.shape[1], 7, generator=g)
    return x, e, ea


def test_graphnet_shapes():
    x, e, ea = _toy_graph()
    net = GraphNet(10, 7, N_TH, N_W, d=16, layers=2)
    o = net(x, e, ea, torch.rand(1, N_TH), n_mesh=40)
    assert o["node"].shape == (40, 5) and o["rov"].shape == (20, 2) and o["curve"].shape == (N_W,) and o["logF"].shape == ()


def test_graphnet_overfits_one_graph():
    torch.manual_seed(0)
    x, e, ea = _toy_graph()
    th = torch.rand(1, N_TH)
    y_node = torch.sin(3 * x[:40, :5]); y_rov = torch.cos(2 * x[40:, :2]); y_c = torch.linspace(0, 1, N_W) ** 0.5
    net = GraphNet(10, 7, N_TH, N_W, d=32, layers=3)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    first = None
    for _ in range(400):
        o = net(x, e, ea, th, 40)
        loss = ((o["node"] - y_node) ** 2).mean() + ((o["rov"] - y_rov) ** 2).mean() + ((o["curve"] - y_c) ** 2).mean() + (o["logF"] - 0.3) ** 2
        first = loss.item() if first is None else first
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.05 * first


def test_unet_overfits_one_design(records, grid):
    """One real design of the pilot (fields of its final step and its curve): the U-Net with the group average fits it."""
    from mlsurr import fe_data as fd
    a, m = records[0]
    g = gr.load_design_grid(a, m, grid, log=lambda *x: None)
    s = fd.final_step(a)
    X = torch.from_numpy(g.inputs[None].copy()); X[:, 1:4] /= 500.0; X[:, 9] /= 50.0
    Y = g.fields[s][None].copy()
    sd = Y.reshape(Y.shape[1], -1).std(1) + 1e-6
    Y = symmetrize_labels(torch.from_numpy(Y / sd[None, :, None, None]).float())
    wg = fd.curve_grid(records)
    Fc, v = fd.curve_on_grid(a, wg)
    c = torch.as_tensor(Fc / Fc.max(), dtype=torch.float32); vm = torch.as_tensor(v, dtype=torch.float32)
    torch.manual_seed(0)
    net = UNet(C_IN, C_OUT, N_TH, len(wg), base=8)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    th = torch.rand(1, N_TH)
    mu = X[:, :1]
    first = None
    for _ in range(150):
        o = sym_forward(net, X, th)
        loss = (((o["field"][:, :9] - Y[:, :9]) ** 2) * mu).sum() / (9 * mu.sum()) + (((o["curve"][0] - c) ** 2) * vm).sum() / vm.sum()
        first = loss.item() if first is None else first
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.2 * first
