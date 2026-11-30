"""Smoke training of L2 (graph network on the TET10 mesh) and L3 (U-Net on the unfolded grid) against the GP baseline (L1) on
the M7 designs of a wbpipe run. Writes outputs/<out>/{gn,unet}.pt, metrics.json, curves.png, fields.png (out = smoke).

    ../Parametrization/bin/python scripts/run_smoke.py                       # pilot_m7, cached data
    ../Parametrization/bin/python scripts/run_smoke.py --recalculate         # rebuild records and grids from the run folder
    ../Parametrization/bin/python scripts/run_smoke.py --gn-epochs 40 --unet-epochs 300
    python scripts/run_smoke.py --out h100_own                               # NVIDIA GPU (device auto finds it), own graph network
    python scripts/run_smoke.py --gn-backend physicsnemo --amp --out h100_nemo   # PhysicsNeMo MeshGraphNet, bfloat16 forward pass

Device: auto = NVIDIA GPU when there is one, otherwise the CPU (the Mac stays on the CPU). The CLAIX job is cluster/train_gn.sh.

Smoke scale: 12 designs (8 train, 2 validation, 2 test). The numbers say whether the path works, not how good the networks are.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlsurr import train as T  # noqa: E402
from mlsurr.device import DEVICES, describe, pick_device  # noqa: E402
from mlsurr.models import GN_BACKENDS  # noqa: E402
from mlsurr.paths import OUT, hms  # noqa: E402


def table(res, gp):
    rows = []
    for part in ("validation", "test"):
        for name, rr in (("GP (L1)", gp[part]), ("GN (L2)", res[part]["gn"]), ("U-Net (L3)", res[part]["unet"]), ("train mean", res[part]["train_mean"])):
            s = T.summarize(rr)
            f = lambda k, pct=True: ("%.1f %%" % (100 * s[k]) if pct else "%.3f" % s[k]) if s.get(k) is not None else "-"   # noqa: E731
            rows.append([part, name, f"{s['n']} ({s['n_peak']})", f("F_max_mape"), f("w_peak_mape"), f("curve_err"),
                         f("relL2_u_z", False), f("relL2_w_cr", False), f("relL2_eps_roving", False)])
    head = ["set", "model", "n (peak)", "F_max err", "w_peak err", "curve err", "relL2 u_z", "relL2 w_cr", "relL2 eps_r"]
    w = [max(len(str(r[i])) for r in rows + [head]) for i in range(len(head))]
    line = lambda r: "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r))   # noqa: E731
    return "\n".join([line(head), line(["-" * x for x in w])] + [line(r) for r in rows])


def plots(D, sp, norm, gn, unet, gp_model, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlsurr import fe_data as fd
    from mlsurr.grid import OUT_CHANNELS
    ids = sp["validation"] + sp["test"]
    fig, ax = plt.subplots(1, len(ids), figsize=(4 * len(ids), 3.3), squeeze=False)
    for A, u in zip(ax[0], ids):
        i = D.uids.index(u); a = D.recs[i][0]; c = a["conv"]
        A.plot(a["w"][c], a["F"][c], "k.", ms=3, label="FE (M7)")
        pg, pu = T.predict_gn(gn, D, i, norm), T.predict_unet(unet, D, i, norm)
        for p, lab, col in ((pg, "GN", "C0"), (pu, "U-Net", "C1")):
            v = p["valid"] > 0.5
            A.plot(D.wg[v], p["curve"][v], color=col, lw=1.4, label=lab)
        m = D.recs[i][1]
        g = gp_model.curve(dict(m["parameters"]), w_axis=D.wg, n_samples=1)
        A.plot(D.wg, g["F"], color="C2", lw=1.4, label="GP")
        A.set_title(f"{u} ({'val' if u in sp['validation'] else 'test'}, {m['mode']})", fontsize=9)
        A.set_xlabel("$w$ [mm]"); A.set_ylabel("$F$ [kN]"); A.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=130); plt.close(fig)
    u = sp["test"][0]; i = D.uids.index(u)
    Gt = D.grids[i].fields[fd.final_step(D.recs[i][0])]; mu = D.grids[i].inputs[0]
    Gg = T.gn_on_grid(D, i, T.predict_gn(gn, D, i, norm)); Gu = T.predict_unet(unet, D, i, norm)["field"]
    chans = [2, 3, 7]
    fig, ax = plt.subplots(len(chans), 3, figsize=(7.5, 3.2 * len(chans)))
    for r, ch in enumerate(chans):
        lo, hi = np.percentile(Gt[ch][mu > 0], [1, 99])
        for cidx, (G, lab) in enumerate(((Gt, "FE"), (Gg, "GN on grid"), (Gu, "U-Net"))):
            ax[r, cidx].imshow(np.where(mu > 0, G[ch], np.nan), origin="lower", vmin=lo, vmax=hi, cmap="viridis")
            ax[r, cidx].set_title(f"{OUT_CHANNELS[ch]}: {lab}", fontsize=9); ax[r, cidx].axis("off")
    fig.suptitle(f"test design {u}, final step, unfolded textile grid", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fields.png", dpi=130); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot_m7")
    ap.add_argument("--recalculate", action="store_true")
    ap.add_argument("--gn-epochs", type=int, default=100)
    ap.add_argument("--gn-width", type=int, default=32)
    ap.add_argument("--gn-layers", type=int, default=5)
    ap.add_argument("--gn-lr", type=float, default=2e-3)
    ap.add_argument("--unet-epochs", type=int, default=400)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--load", default="", help="comma list of gn, unet: read outputs/<out>/<model>.pt instead of training it")
    ap.add_argument("--device", default="auto", choices=DEVICES, help="auto = NVIDIA GPU when there is one, otherwise the CPU")
    ap.add_argument("--gn-backend", default="own", choices=sorted(GN_BACKENDS), help="graph network: own GraphNet or NVIDIA PhysicsNeMo MeshGraphNet")
    ap.add_argument("--amp", action="store_true", help="bfloat16 forward pass of the graph network (NVIDIA GPU)")
    ap.add_argument("--out", default="smoke", help="folder under outputs/ (one per device and backend, so runs do not overwrite each other)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = pick_device(a.device)
    print("device:", describe(dev))
    out = OUT / a.out; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D = T.prepare(a.run, recalculate=a.recalculate)
    sp = T.split(D.uids, seed=a.seed)
    print("split:", json.dumps(sp))
    ix = {u: i for i, u in enumerate(D.uids)}
    norm = T.fit_norm(D, [ix[u] for u in sp["train"]])
    gp_model, gp, gp_s = T.gp_baseline(D, sp)
    load = set(filter(None, a.load.split(",")))
    print(f"L2 graph network: " + ("read from gn.pt" if "gn" in load else f"{a.gn_epochs} epochs on {len(sp['train'])} designs"))
    if "gn" in load:
        gn, gn_info = T.load_checkpoint("gn", out / "gn.pt", D)
    else:
        gn, gn_info = T.train_gn(D, sp, norm, epochs=a.gn_epochs, lr=a.gn_lr, d=a.gn_width, layers=a.gn_layers, ckpt=out / "gn.pt",
                                 backend=a.gn_backend, device=a.device, amp=a.amp)
    print(f"  GN: {gn_info['params']} parameters, best epoch {gn_info['best_epoch']}, {hms(gn_info['seconds'])}")
    print(f"L3 U-Net: " + ("read from unet.pt" if "unet" in load else f"{a.unet_epochs} epochs on {len(sp['train'])} designs, mirror-group average, symmetrised labels"))
    if "unet" in load:
        unet, un_info = T.load_checkpoint("unet", out / "unet.pt", D)
    else:
        unet, un_info = T.train_unet(D, sp, norm, epochs=a.unet_epochs, ckpt=out / "unet.pt", device=a.device)
    print(f"  U-Net: {un_info['params']} parameters, best epoch {un_info['best_epoch']}, {hms(un_info['seconds'])}")
    te = time.time()
    res = T.evaluate(D, sp, norm, gn=gn, unet=unet)
    t_eval = time.time() - te
    plots(D, sp, norm, gn, unet, gp_model, out)
    tab = table(res, gp)
    print("\nSMOKE SCALE (12 designs; 8 train / 2 validation / 2 test): errors on designs not seen in training\n" + tab)
    summ = {part: dict(gp=T.summarize(gp[part]), gn=T.summarize(res[part]["gn"]), unet=T.summarize(res[part]["unet"]),
                       train_mean=T.summarize(res[part]["train_mean"])) for part in ("validation", "test")}
    summ["train"] = dict(gn=T.summarize(res["train"]["gn"]), unet=T.summarize(res["train"]["unet"]))
    metrics = dict(scale="smoke: 12 pilot designs, not a result", device=describe(dev), run=a.run, split=sp, designs=len(D.uids),
                   data=dict(grid=list(D.grid.shape), cell_mm=[D.grid.s_x, D.grid.s_y], w_axis_points=len(D.wg), dw_mm=float(D.wg[0]),
                             graph_nodes_mean=float(np.mean([q.x.shape[0] for q in D.graphs])), graph_edges_mean=float(np.mean([q.edges.shape[1] for q in D.graphs])),
                             modes=dict(zip(D.uids, D.modes)), censored=dict(zip(D.uids, D.censored.tolist())),
                             mesh_match_mm={m["uid"]: m["mesh_match_mm"] for _, m in D.recs},
                             result_files={m["uid"]: m["result_file"] for _, m in D.recs}, fesolver={m["uid"]: m["fesolver"] for _, m in D.recs},
                             prepare_time={k: hms(v) for k, v in D.seconds.items()}),
                   summary=summ, per_design=dict(gp=gp, nets={p: res[p] for p in ("train", "validation", "test")}),
                   training=dict(gn={k: v for k, v in gn_info.items() if k != "history"} | dict(time=hms(gn_info["seconds"])),
                                 unet={k: v for k, v in un_info.items() if k != "history"} | dict(time=hms(un_info["seconds"])),
                                 gp=dict(time=hms(gp_s))),
                   history=dict(gn=gn_info["history"], unet=un_info["history"]),
                   eval_time=hms(t_eval), total_time=hms(time.time() - t0), torch=torch.__version__, threads=torch.get_num_threads(), table=tab)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"\nwritten: {out}/gn.pt, unet.pt, metrics.json, curves.png, fields.png; total {hms(time.time() - t0)}")


if __name__ == "__main__":
    main()
