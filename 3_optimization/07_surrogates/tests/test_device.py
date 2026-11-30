"""The hardware and backend switches: device choice, the PhysicsNeMo graph network, the bfloat16 forward pass, checkpoints that
move between devices, and the records read from the cache alone (the CLAIX layout)."""
import math

import numpy as np
import pytest
import torch

from mlsurr import device as dv
from mlsurr.models import GN_BACKENDS, GraphNet, graphnet

N_TH, N_W = 6, 20


def _toy_graph(n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 10, generator=g)
    i = torch.arange(n - 1)
    e = torch.stack([torch.cat([i, i + 1]), torch.cat([i + 1, i])])
    return x, e, torch.rand(e.shape[1], 7, generator=g)


def test_auto_device_is_cuda_or_cpu(monkeypatch):
    monkeypatch.delenv("ML_DEVICE", raising=False)
    assert dv.pick_device("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")      # never MPS without being asked
    monkeypatch.setenv("ML_DEVICE", "cpu")
    assert dv.pick_device("auto").type == "cpu" and dv.pick_device(None).type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            dv.pick_device("cuda")
    assert dv.describe(torch.device("cpu")).startswith("cpu")


def test_backend_switch():
    assert isinstance(graphnet("own", 10, 7, N_TH, N_W, d=16, layers=2), GraphNet) and set(GN_BACKENDS) == {"own", "physicsnemo"}
    with pytest.raises(ValueError):
        graphnet("dgl", 10, 7, N_TH, N_W)


def test_physicsnemo_backend_shapes_and_overfit():
    pytest.importorskip("physicsnemo"); pytest.importorskip("torch_geometric"); pytest.importorskip("torch_scatter")
    torch.manual_seed(0)
    x, e, ea = _toy_graph()
    th = torch.rand(1, N_TH)
    net = graphnet("physicsnemo", 10, 7, N_TH, N_W, d=32, layers=3)
    o = net(x, e, ea, th, n_mesh=40)
    own = GraphNet(10, 7, N_TH, N_W, d=32, layers=3)(x, e, ea, th, n_mesh=40)
    assert {k: v.shape for k, v in o.items()} == {k: v.shape for k, v in own.items()}              # same output as the own network
    y_node = torch.sin(3 * x[:40, :5]); y_rov = torch.cos(2 * x[40:, :2]); y_c = torch.linspace(0, 1, N_W) ** 0.5
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    first = None
    for _ in range(400):
        o = net(x, e, ea, th, 40)
        loss = ((o["node"] - y_node) ** 2).mean() + ((o["rov"] - y_rov) ** 2).mean() + ((o["curve"] - y_c) ** 2).mean() + (o["logF"] - 0.3) ** 2
        first = loss.item() if first is None else first
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.05 * first


def test_physicsnemo_messages_flow_to_the_receiver():
    """A change of one node's features reaches its receivers after one step and not the nodes two edges away."""
    pytest.importorskip("physicsnemo"); pytest.importorskip("torch_scatter")
    torch.manual_seed(0)
    x, _, _ = _toy_graph(n=5)
    e = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])                                              # directed chain 0 -> 1 -> 2 -> 3 -> 4
    ea = torch.rand(4, 7); th = torch.rand(1, N_TH)
    net = graphnet("physicsnemo", 10, 7, N_TH, N_W, d=16, layers=1).eval()
    x2 = x.clone(); x2[0] += 1.0
    with torch.no_grad():
        d = (net(x2, e, ea, th, 5)["node"] - net(x, e, ea, th, 5)["node"]).abs().sum(1)
    assert d[0] > 0 and d[1] > 0 and torch.all(d[2:] == 0)


def test_bfloat16_forward_pass_matches_float32():
    torch.manual_seed(0)
    x, e, ea = _toy_graph()
    net = GraphNet(10, 7, N_TH, N_W, d=32, layers=3).eval()
    th = torch.rand(1, N_TH)
    with torch.no_grad():
        ref = net(x, e, ea, th, 40)
        with dv.autocast(torch.device("cpu"), True):
            low = net(x, e, ea, th, 40)
    assert low["node"].dtype == torch.bfloat16
    for k in ref:
        assert torch.allclose(low[k].float(), ref[k], atol=0.05), k                              # 8-bit mantissa: about 3 digits
    assert isinstance(dv.autocast(torch.device("mps"), True), type(dv.autocast(torch.device("cpu"), False)))   # no bfloat16 on MPS


def _one_epoch(records, tmp_path, **kw):
    from mlsurr import train as T
    D = T.prepare("pilot_m7", log=lambda *a: None)
    sp = dict(train=D.uids[:1], validation=D.uids[1:2], test=[], seed=0)
    norm = T.fit_norm(D, [0])
    model, info = T.train_gn(D, sp, norm, epochs=1, d=16, layers=2, log=lambda *a: None, ckpt=tmp_path / "gn.pt", **kw)
    return T, D, norm, model, info


def test_checkpoint_round_trip_on_the_cpu(records, tmp_path):
    T, D, norm, model, info = _one_epoch(records, tmp_path, device="cpu")
    assert info["backend"] == "own" and info["device"].startswith("cpu") and math.isfinite(info["best_validation"])
    again, info2 = T.load_checkpoint("gn", tmp_path / "gn.pt", D)
    a, b = T.predict_gn(model, D, 1, norm), T.predict_gn(again, D, 1, norm)
    assert np.array_equal(a["node"], b["node"]) and a["F_max"] == b["F_max"] and info2["backend"] == "own"


def test_gpu_checkpoint_is_read_on_the_cpu(records, tmp_path):
    """Train on the GPU of this machine (CUDA on CLAIX, MPS on the Mac), read the checkpoint on the CPU: same prediction."""
    name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    if name is None:
        pytest.skip("no GPU on this machine")
    T, D, norm, model, info = _one_epoch(records, tmp_path, device=name)
    assert info["device"].startswith(name) and next(model.parameters()).device.type == name
    cpu, _ = T.load_checkpoint("gn", tmp_path / "gn.pt", D)
    assert next(cpu.parameters()).device.type == "cpu"
    a, b = T.predict_gn(model, D, 1, norm), T.predict_gn(cpu, D, 1, norm)
    assert np.allclose(a["node"], b["node"], rtol=1e-3, atol=1e-3 * np.abs(b["node"]).max()) and abs(a["F_max"] / b["F_max"] - 1) < 1e-3


def test_records_from_the_cache_alone(records, tmp_path):
    from mlsurr import fe_data as fd
    cached = fd.load_run("pilot_m7", run_root=tmp_path, log=lambda *a: None)                    # no run folder under tmp_path
    assert [m["uid"] for _, m in cached] == [m["uid"] for _, m in records]                       # same designs, same order, so the same split
    assert all(np.array_equal(a["F"], b["F"]) for (a, _), (b, _) in zip(cached, records))
    with pytest.raises(FileNotFoundError):
        fd.load_run("pilot_m7", recalculate=True, run_root=tmp_path)
