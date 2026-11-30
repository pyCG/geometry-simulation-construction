"""Data assembly, split by design, normalisation, training of the graph network (L2) and the U-Net (L3), the GP baseline (L1,
wbpipe.curve_gp, used read-only) and the common metrics.

Metrics on designs a model has not seen (validation or test), the same function for the three models:
    F_max error     |F_max,pred / F_max,FE - 1| (runs whose force still rises at their end carry only a lower bound of F_max and
                    are left out, as in wbpipe.curve_gp.evaluate)
    w_peak error    |w_peak,pred / w_peak,FE - 1|, same runs
    curve error     mean |F_pred(w_i) - F_FE(w_i)| / F_max,FE over the FE steps in equilibrium up to the peak (curve_gp.curve_error)
    fields (networks only, final step = last step in equilibrium, on the textile grid, cells weighted by mu): relative L2
                    error ||pred - FE|| / ||FE|| of u_z, of w_cr (both faces), of the roving strains (warp and weft); the same for the
                    trivial predictor 'mean field of the training designs'. The graph network's skin and roving predictions are moved
                    onto the grid by the same transfer as the FE fields, so both networks are scored on the same cells; its own
                    errors on the skin nodes and roving pieces are reported as well.

Hardware and backend (device.py, models.graphnet): every training function takes device ("auto" = NVIDIA GPU when there is one,
otherwise the CPU), the graph network also backend ("own" | "physicsnemo") and amp (bfloat16 forward pass). The defaults are
the CPU run of the smoke milestone. Checkpoints hold CPU tensors, so a network trained on the H100 is read on the Mac.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import fe_data as fd
from . import grid as gr
from .device import autocast, describe, peak_memory_gb, pick_device
from .graph import build_graph
from .models import UNet, graphnet, sym_forward, symmetrize_labels
from .paths import OUT, add_thesis_packages, hms

REFERENCE = "93bf65ec7c"                          # WB2.0, always a training design
MODE_INDEX = dict(rupture=0, crushing=2)          # mechanism head: R, H, C; runs without failure carry no mode label


def theta_ranges():
    add_thesis_packages()
    from wbpipe.curve_gp import FEATURES          # the scaling of the GP baseline, so all three models see the same inputs
    return np.array([FEATURES[k] for k in fd.THETA], float)


# ------------------------------------------------------------------------------------------------------------- data
@dataclass
class Data:
    run: str
    recs: list
    grid: gr.Grid
    grids: list
    graphs: list
    wg: np.ndarray
    curves: np.ndarray            # (n, W) F [kN] on wg
    valid: np.ndarray             # (n, W)
    F_max: np.ndarray
    w_peak: np.ndarray
    censored: np.ndarray
    modes: list
    uids: list
    theta01: np.ndarray           # (n, n_theta) scaled to [0, 1]
    seconds: dict = field(default_factory=dict)


def prepare(run: str = "pilot_m7", recalculate: bool = False, log=print) -> Data:
    t0 = time.time()
    recs = fd.load_run(run, recalculate=recalculate, log=log)
    t1 = time.time()
    g = gr.campaign_grid(recs)
    grids = [gr.load_design_grid(a, m, g, recalculate=recalculate, log=log) for a, m in recs]
    t2 = time.time()
    graphs = [build_graph(a, m) for a, m in recs]
    t3 = time.time()
    wg = fd.curve_grid(recs)
    cv = [fd.curve_on_grid(a, wg) for a, _ in recs]
    peak = []
    for a, m in recs:
        c = a["conv"]; Fc, wc = a["F"][c], a["w"][c]; k = int(np.argmax(Fc))
        peak.append((Fc[k], wc[k], m["mode"] == "none" and k == len(c) - 1))
    lo_hi = theta_ranges()
    th = np.stack([a["theta"] for a, _ in recs])
    log(f"data: {len(recs)} designs, grid {g.shape[0]} x {g.shape[1]}, w axis {len(wg)} points to {wg[-1]:.1f} mm, "
        f"graph {np.mean([q.x.shape[0] for q in graphs]):.0f} nodes / {np.mean([q.edges.shape[1] for q in graphs]):.0f} edges on average; "
        f"records {hms(t1 - t0)}, grids {hms(t2 - t1)}, graphs {hms(t3 - t2)}")
    return Data(run=run, recs=recs, grid=g, grids=grids, graphs=graphs, wg=wg, curves=np.stack([c for c, _ in cv]), valid=np.stack([v for _, v in cv]),
                F_max=np.array([p[0] for p in peak]), w_peak=np.array([p[1] for p in peak]), censored=np.array([p[2] for p in peak]),
                modes=[m["mode"] for _, m in recs], uids=[m["uid"] for _, m in recs],
                theta01=((th - lo_hi[:, 0]) / (lo_hi[:, 1] - lo_hi[:, 0])).astype(np.float32),
                seconds=dict(records=t1 - t0, grids=t2 - t1, graphs=t3 - t2))


def split(uids: list, n_val: int = 2, n_test: int = 2, seed: int = 1) -> dict:
    """Split by design: the reference design trains, the others are shuffled into test, validation and training."""
    rest = [u for u in uids if u != REFERENCE]
    rng = np.random.default_rng(seed); rng.shuffle(rest)
    test, val = rest[:n_test], rest[n_test:n_test + n_val]
    train = [u for u in uids if u not in test and u not in val]
    return dict(train=train, validation=val, test=test, seed=seed)


@dataclass
class Norm:
    F_ref: float
    logF: tuple
    logw: tuple
    node: tuple                   # mean, std (5,) of the skin-node targets
    rov: tuple                    # mean, std of eps
    cell: tuple                   # mean, std (C_out,) of the grid fields (mu-weighted)


def fit_norm(D: Data, idx: list) -> Norm:
    ok = [i for i in idx if not D.censored[i]]
    lF, lw = np.log(D.F_max[ok]), np.log(D.w_peak[ok])
    Y = np.vstack([D.graphs[i].y_node for i in idx]); E = np.concatenate([D.graphs[i].y_rov[:, 0] for i in idx])
    G = np.stack([D.grids[i].fields[fd.final_step(D.recs[i][0])] for i in idx]); mu = np.stack([D.grids[i].inputs[0] for i in idx])[:, None]
    gm = (G * mu).sum((0, 2, 3)) / mu.sum(); gs = np.sqrt((((G - gm[None, :, None, None]) ** 2) * mu).sum((0, 2, 3)) / mu.sum())
    gm[9:], gs[9:] = 0.0, 1.0                                            # broken flags stay 0/1 (BCE)
    sd = lambda v: max(float(np.std(v)), 1e-3)                           # noqa: E731
    return Norm(F_ref=float(D.curves[idx].max()), logF=(float(lF.mean()), sd(lF)), logw=(float(lw.mean()), sd(lw)),
                node=(Y.mean(0), np.maximum(Y.std(0), 1e-6)), rov=(float(E.mean()), max(float(E.std()), 1e-6)),
                cell=(gm.astype(np.float32), np.maximum(gs, 1e-6).astype(np.float32)))


# ------------------------------------------------------------------------------------------------------------- losses
def _path_loss(curve, valid_logit, F_true, v_true, F_ref):
    v = torch.as_tensor(v_true, dtype=torch.float32, device=curve.device)
    c = torch.as_tensor(F_true / F_ref, dtype=torch.float32, device=curve.device)
    lc = (((curve - c) ** 2) * v).sum() / v.sum().clamp_min(1)
    lv = F.binary_cross_entropy_with_logits(valid_logit, v)
    return lc, lv


def _scalar_loss(pred, target, censored):
    """Squared error; for a run without a peak (censored) only a prediction below the lower bound is penalised."""
    d = pred - target
    return (torch.relu(-d) ** 2) if censored else d ** 2


def gn_tensors(D: Data, i: int, norm: Norm, device="cpu"):
    q = D.graphs[i]
    t = dict(x=torch.from_numpy(q.x), edges=torch.from_numpy(q.edges), ea=torch.from_numpy(q.edge_attr),
             theta=torch.from_numpy(D.theta01[i][None]), skin=torch.from_numpy(q.skin.astype(np.int64)),
             y_node=torch.from_numpy(((q.y_node - norm.node[0]) / norm.node[1]).astype(np.float32)),
             y_eps=torch.from_numpy(((q.y_rov[:, 0] - norm.rov[0]) / norm.rov[1]).astype(np.float32)),
             y_brk=torch.from_numpy(q.y_rov[:, 1]))
    return dict({k: v.to(device) for k, v in t.items()}, n_mesh=q.n_mesh)


def gn_loss(model, t, D, i, norm, amp=False):
    with autocast(t["x"].device, amp):
        o = model(t["x"], t["edges"], t["ea"], t["theta"], t["n_mesh"])
    o = {k: v.float() for k, v in o.items()}                              # the loss in float32, also after a bfloat16 forward pass
    ln = F.mse_loss(o["node"][t["skin"]], t["y_node"])
    lr = F.mse_loss(o["rov"][:, 0], t["y_eps"]) + 0.5 * F.binary_cross_entropy_with_logits(o["rov"][:, 1], t["y_brk"])
    lc, lv = _path_loss(o["curve"], o["valid"], D.curves[i], D.valid[i], norm.F_ref)
    cen = bool(D.censored[i])
    lF = _scalar_loss(o["logF"], (math.log(D.F_max[i]) - norm.logF[0]) / norm.logF[1], cen)
    lw = 0 * o["logw"] if cen else (o["logw"] - (math.log(D.w_peak[i]) - norm.logw[0]) / norm.logw[1]) ** 2
    parts = dict(node=ln, rov=lr, curve=lc, valid=lv, logF=lF, logw=lw)
    return sum(parts.values()), parts, o


def unet_batch(D: Data, idx: list, norm: Norm, sym_labels: bool = True):
    X = torch.from_numpy(np.stack([D.grids[i].inputs for i in idx]))
    sc = np.ones(X.shape[1], np.float32); sc[1:4] = 1 / 500.0; sc[9] = 1 / 50.0     # positions / 500 mm, h / 50 mm
    X = X * torch.from_numpy(sc).view(1, -1, 1, 1)
    Y = np.stack([D.grids[i].fields[fd.final_step(D.recs[i][0])] for i in idx])
    Y = torch.from_numpy((Y - norm.cell[0][None, :, None, None]) / norm.cell[1][None, :, None, None])
    if sym_labels:
        Y = symmetrize_labels(Y)
    return X, Y, torch.from_numpy(D.theta01[idx])


def unet_loss(model, X, Y, theta, D, idx, norm, sym=True):
    o = sym_forward(model, X, theta) if sym else model(X, theta)
    mu = X[:, :1]
    cont = slice(0, 9)
    lf = (((o["field"][:, cont] - Y[:, cont]) ** 2) * mu).sum() / (mu.sum() * 9)
    lb = (F.binary_cross_entropy_with_logits(o["field"][:, 9:], Y[:, 9:], reduction="none") * mu).sum() / (mu.sum() * 2)
    lc = lv = lF = lw = lm = 0.0
    for b, i in enumerate(idx):
        c_, v_ = _path_loss(o["curve"][b], o["valid"][b], D.curves[i], D.valid[i], norm.F_ref)
        lc = lc + c_; lv = lv + v_
        cen = bool(D.censored[i])
        lF = lF + _scalar_loss(torch.log(o["Fmax"][b].clamp_min(1e-6)), math.log(D.F_max[i] / norm.F_ref), cen)
        if not cen:
            lw = lw + (o["logw"][b] - (math.log(D.w_peak[i]) - norm.logw[0]) / norm.logw[1]) ** 2
        if D.modes[i] in MODE_INDEX:
            lm = lm + 0.1 * F.nll_loss(torch.log(o["pi"][b:b + 1].clamp_min(1e-9)), torch.tensor([MODE_INDEX[D.modes[i]]], device=X.device))
    n = len(idx)
    parts = dict(field=lf, broken=lb, curve=lc / n, valid=lv / n, logF=lF / n, logw=lw / n, mode=lm / n)
    return sum(parts.values()), parts, o


# ------------------------------------------------------------------------------------------------------------- training
def _cpu_state(model) -> dict:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def train_gn(D: Data, sp: dict, norm: Norm, epochs: int = 60, lr: float = 1e-3, d: int = 32, layers: int = 6, seed: int = 0, log=print, ckpt: Path | None = None,
             backend: str = "own", device: str = "auto", amp: bool = False):
    torch.manual_seed(seed)
    dev = pick_device(device)
    ix = {u: i for i, u in enumerate(D.uids)}
    tr, va = [ix[u] for u in sp["train"]], [ix[u] for u in sp["validation"]]
    q = D.graphs[0]
    model = graphnet(backend, q.x.shape[1], q.edge_attr.shape[1], D.theta01.shape[1], len(D.wg), d=d, layers=layers).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(tr))
    T = {i: gn_tensors(D, i, norm, dev) for i in tr + va}
    log(f"  GN backend {backend}, {describe(dev)}" + (", bfloat16 forward pass" if amp else ""))
    best, hist, t0 = (math.inf, None, -1), [], time.time()
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train(); tl = 0.0
        for i in rng.permutation(tr):
            loss, _, _ = gn_loss(model, T[i], D, i, norm, amp)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item() / len(tr)
        model.eval()
        with torch.no_grad():
            vl = sum(float(gn_loss(model, T[i], D, i, norm, amp)[0]) for i in va) / max(len(va), 1)
        hist.append(dict(epoch=ep + 1, train=tl, validation=vl, seconds=time.time() - t0))
        if vl < best[0]:
            best = (vl, _cpu_state(model), ep + 1)
        if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
            log(f"  GN epoch {ep + 1:4d}: train {tl:.4f}, validation {vl:.4f}  [{hms(time.time() - t0)}]")
    model.load_state_dict(best[1])
    sec = time.time() - t0
    info = dict(epochs=epochs, best_epoch=best[2], best_validation=best[0], seconds=sec, params=sum(p.numel() for p in model.parameters()),
                d=d, layers=layers, lr=lr, backend=backend, device=describe(dev), amp=amp, seconds_per_epoch=sec / max(epochs, 1),
                peak_memory_gb=peak_memory_gb(dev), history=hist)
    if ckpt:
        torch.save(dict(state=_cpu_state(model), info=info, norm=norm.__dict__, split=sp), ckpt)
    return model, info


def load_checkpoint(kind: str, path: Path, D: Data, device: str = "cpu"):
    """A trained network and its training record from a checkpoint of train_gn / train_unet (written on any device)."""
    ck = torch.load(path, weights_only=False, map_location="cpu")
    info = ck["info"]
    if kind == "gn":
        q = D.graphs[0]
        model = graphnet(info.get("backend", "own"), q.x.shape[1], q.edge_attr.shape[1], D.theta01.shape[1], len(D.wg), d=info["d"], layers=info["layers"])
    else:
        model = UNet(len(gr.IN_CHANNELS), len(gr.OUT_CHANNELS), D.theta01.shape[1], len(D.wg), base=info["base"])
    model.load_state_dict(ck["state"]); model.to(pick_device(device)).eval()
    info.setdefault("history", [])
    return model, info


def train_unet(D: Data, sp: dict, norm: Norm, epochs: int = 400, lr: float = 2e-3, base: int = 16, sym: bool = True, seed: int = 0,
               log=print, ckpt: Path | None = None, device: str = "auto"):
    torch.manual_seed(seed)
    dev = pick_device(device)
    ix = {u: i for i, u in enumerate(D.uids)}
    tr, va = [ix[u] for u in sp["train"]], [ix[u] for u in sp["validation"]]
    model = UNet(len(gr.IN_CHANNELS), len(gr.OUT_CHANNELS), D.theta01.shape[1], len(D.wg), base=base).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt, Tt = (t.to(dev) for t in unet_batch(D, tr, norm, sym_labels=sym)); Xv, Yv, Tv = (t.to(dev) for t in unet_batch(D, va, norm, sym_labels=sym))
    log(f"  U-Net on {describe(dev)}")
    best, hist, t0 = (math.inf, None, -1), [], time.time()
    for ep in range(epochs):
        model.train()
        loss, _, _ = unet_loss(model, Xt, Yt, Tt, D, tr, norm, sym)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(unet_loss(model, Xv, Yv, Tv, D, va, norm, sym)[0])
        hist.append(dict(epoch=ep + 1, train=loss.item(), validation=vl, seconds=time.time() - t0))
        if vl < best[0]:
            best = (vl, _cpu_state(model), ep + 1)
        if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
            log(f"  U-Net epoch {ep + 1:4d}: train {loss.item():.4f}, validation {vl:.4f}, T {float(F.softplus(model.t_raw)):.3f}  [{hms(time.time() - t0)}]")
    model.load_state_dict(best[1])
    sec = time.time() - t0
    info = dict(epochs=epochs, best_epoch=best[2], best_validation=best[0], seconds=sec, params=sum(p.numel() for p in model.parameters()),
                base=base, lr=lr, sym=sym, T=float(F.softplus(model.t_raw)), device=describe(dev), seconds_per_epoch=sec / max(epochs, 1),
                peak_memory_gb=peak_memory_gb(dev), history=hist)
    if ckpt:
        torch.save(dict(state=_cpu_state(model), info=info, norm=norm.__dict__, split=sp), ckpt)
    return model, info


# ------------------------------------------------------------------------------------------------------------- prediction
def _device_of(model) -> torch.device:
    return next(model.parameters()).device


def predict_gn(model, D, i, norm):
    model.eval()
    with torch.no_grad():
        t = gn_tensors(D, i, norm, _device_of(model))
        o = model(t["x"], t["edges"], t["ea"], t["theta"], t["n_mesh"])
    o = {k: v.float().cpu() for k, v in o.items()}
    node = o["node"].numpy()[D.graphs[i].skin] * norm.node[1] + norm.node[0]
    eps = o["rov"][:, 0].numpy() * norm.rov[1] + norm.rov[0]
    brk = torch.sigmoid(o["rov"][:, 1]).numpy()
    return dict(curve=o["curve"].numpy() * norm.F_ref, valid=torch.sigmoid(o["valid"]).numpy(),
                F_max=math.exp(float(o["logF"]) * norm.logF[1] + norm.logF[0]), w_peak=math.exp(float(o["logw"]) * norm.logw[1] + norm.logw[0]),
                node=node, eps=eps, broken=brk)


def predict_unet(model, D, i, norm, sym=True):
    model.eval()
    X, _, Th = unet_batch(D, [i], norm, sym_labels=False)
    X, Th = X.to(_device_of(model)), Th.to(_device_of(model))
    with torch.no_grad():
        o = sym_forward(model, X, Th) if sym else model(X, Th)
    o = {k: v.float().cpu() for k, v in o.items()}
    f = o["field"][0].numpy()
    f = f * norm.cell[1][:, None, None] + norm.cell[0][:, None, None]
    f[9:] = 1 / (1 + np.exp(-f[9:]))
    return dict(curve=o["curve"][0].numpy() * norm.F_ref, valid=torch.sigmoid(o["valid"][0]).numpy(), F_max=float(o["Fmax"][0]) * norm.F_ref,
                w_peak=math.exp(float(o["logw"][0]) * norm.logw[1] + norm.logw[0]), field=f, pi=o["pi"][0].numpy(), Fm=o["Fm"][0].numpy() * norm.F_ref)


def gn_on_grid(D, i, p) -> np.ndarray:
    """The graph network's skin and roving predictions moved onto the textile grid by the transfer of the FE fields."""
    a, m = D.recs[i]
    b = dict(a)
    b["u"] = p["node"][None, :, 0:3].astype(np.float32); b["w_cr"] = p["node"][None, :, 3].astype(np.float32)
    b["eta_c"] = p["node"][None, :, 4].astype(np.float32)
    b["eps"] = p["eps"][None].astype(np.float32); b["broken"] = (p["broken"][None] > 0.5).astype(np.int8)
    return gr.build_design_grid(b, m, D.grid).fields[0]


# ------------------------------------------------------------------------------------------------------------- metrics
def curve_metrics(D, i, curve_fn, F_max_pred, w_peak_pred) -> dict:
    a = D.recs[i][0]
    c = a["conv"]; w, Fv = np.r_[0.0, a["w"][c]], np.r_[0.0, a["F"][c]]
    k = int(np.argmax(Fv))
    Fp = curve_fn(w[1:k + 1])
    out = dict(uid=D.uids[i], F_max_FE=float(D.F_max[i]), F_max_pred=float(F_max_pred), w_peak_FE=float(D.w_peak[i]), w_peak_pred=float(w_peak_pred),
               censored=bool(D.censored[i]), curve_err=float(np.nanmean(np.abs(Fp - Fv[1:k + 1])) / D.F_max[i]))
    if not D.censored[i]:
        out.update(F_max_err=abs(F_max_pred / D.F_max[i] - 1), w_peak_err=abs(w_peak_pred / D.w_peak[i] - 1))
    else:
        out.update(F_max_above_bound=bool(F_max_pred >= D.F_max[i]))
    return out


def _rel(pred, true, mu):
    num = np.sqrt(((pred - true) ** 2 * mu).sum()); den = np.sqrt((true ** 2 * mu).sum())
    return float(num / max(den, 1e-12))


def field_metrics(G_pred, G_true, mu) -> dict:
    return dict(u_z=_rel(G_pred[2], G_true[2], mu), w_cr=_rel(G_pred[3:5], G_true[3:5], mu[None]), eta_c=_rel(G_pred[5:7], G_true[5:7], mu[None]),
                eps_roving=_rel(G_pred[7:9], G_true[7:9], mu[None]))


def summarize(rows: list) -> dict:
    pk = [r for r in rows if "F_max_err" in r]
    ce = [r["curve_err"] for r in rows if "curve_err" in r]
    s = dict(n=len(rows), n_peak=len(pk), curve_err=float(np.mean(ce)) if ce else None)
    if pk:
        s.update(F_max_mape=float(np.mean([r["F_max_err"] for r in pk])), F_max_maxerr=float(np.max([r["F_max_err"] for r in pk])),
                 w_peak_mape=float(np.mean([r["w_peak_err"] for r in pk])))
    for k in ("u_z", "w_cr", "eta_c", "eps_roving"):
        v = [r["fields"][k] for r in rows if "fields" in r]
        if v:
            s[f"relL2_{k}"] = float(np.mean(v))
    return s


def gp_baseline(D: Data, sp: dict, log=print):
    """L1: wbpipe.curve_gp.CurveGP on the same training designs, scored with the same metric functions."""
    add_thesis_packages()
    import pandas as pd
    from wbpipe import curve_gp as cg
    t0 = time.time()
    rows = []
    for (a, m), u in zip(D.recs, D.uids):
        q = cg.curve_numbers(m["result"])
        x = {f: float(m["parameters"].get(f, cg.DEFAULTS[f])) for f in cg.FEATURES}
        rows.append(dict(uid=u, set="train" if u in sp["train"] else "validation" if u in sp["validation"] else "test", **x, **q))
    df = pd.DataFrame(rows)
    train = df[df["set"] == "train"]
    model = cg.CurveGP(cg.used_features(train), seed=1).fit(train)
    out = {}
    for part in ("validation", "test"):
        res = []
        for u in sp[part]:
            i = D.uids.index(u); row = df[df["uid"] == u].iloc[0]
            nb = model.numbers(df[df["uid"] == u])
            Fp, wp = math.exp(nb["logF"][0][0]), math.exp(nb["logw"][0][0])
            res.append(curve_metrics(D, i, lambda w, r=row: model.curve(r.to_dict(), w_axis=np.asarray(w), n_samples=1)["F"], Fp, wp))
        out[part] = res
    log(f"  GP (L1): {len(train)} training designs, inputs {model.features}, {len(model.modes)} shapes, {hms(time.time() - t0)}")
    return model, out, time.time() - t0


def evaluate(D: Data, sp: dict, norm: Norm, gn=None, unet=None, sym=True) -> dict:
    ix = {u: i for i, u in enumerate(D.uids)}
    tr = [ix[u] for u in sp["train"]]
    mean_field = np.mean([D.grids[i].fields[fd.final_step(D.recs[i][0])] for i in tr], axis=0)
    res = {}
    for part in ("train", "validation", "test"):
        R = dict(gn=[], unet=[], train_mean=[])
        for u in sp[part]:
            i = ix[u]
            G_true = D.grids[i].fields[fd.final_step(D.recs[i][0])]; mu = D.grids[i].inputs[0]
            R["train_mean"].append(dict(uid=u, fields=field_metrics(mean_field, G_true, mu)))
            if gn is not None:
                p = predict_gn(gn, D, i, norm)
                r = curve_metrics(D, i, lambda w, p=p: np.interp(w, D.wg, p["curve"]), p["F_max"], p["w_peak"])
                r["fields"] = field_metrics(gn_on_grid(D, i, p), G_true, mu)
                y = D.graphs[i].y_node
                r["fields_native"] = dict(u_z_skin=float(np.linalg.norm(p["node"][:, 2] - y[:, 2]) / np.linalg.norm(y[:, 2])),
                                          w_cr_skin=float(np.linalg.norm(p["node"][:, 3] - y[:, 3]) / max(np.linalg.norm(y[:, 3]), 1e-12)),
                                          eps_pieces=float(np.linalg.norm(p["eps"] - D.graphs[i].y_rov[:, 0]) / np.linalg.norm(D.graphs[i].y_rov[:, 0])))
                R["gn"].append(r)
            if unet is not None:
                p = predict_unet(unet, D, i, norm, sym)
                r = curve_metrics(D, i, lambda w, p=p: np.interp(w, D.wg, p["curve"]), p["F_max"], p["w_peak"])
                r["fields"] = field_metrics(p["field"], G_true, mu)
                r["mechanism"] = dict(pi=dict(zip(UNet.MECH, p["pi"].round(3).tolist())), F_m=dict(zip(UNet.MECH, p["Fm"].round(2).tolist())), mode_FE=D.modes[i])
                R["unet"].append(r)
        res[part] = R
    return res
