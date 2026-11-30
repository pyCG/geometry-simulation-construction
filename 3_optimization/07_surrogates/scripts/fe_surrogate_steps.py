"""The FE surrogate of the MDO (Part B of notebooks/mdo_surrogate.ipynb), one function per cell: the DoE of the module and the curve GP on
the M7 runs (v10 model) of the WB-Workflow's DoE campaign.

Moved from 14_Production/wbpipe/gp_steps.py on 27 Nov 2026 (user: "the FE surrogate is based on the M7 ... you can move it to 12, because
after we solve MK, the next surrogate will be the FE for the MDO"). The GP itself (wbpipe.curve_gp), the DoE (wbpipe.doe) and the FE
campaign (wbpipe.doe_fe, python -m wbpipe doe) stay in 14_Production (here platform/14_workflow_orchestration), which runs them; this module reads them. Every expensive step is cached
on disk (platform/14_workflow_orchestration/runs/surrogate/...) and read again unless recalculate=True.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys

PROD = Path(__file__).resolve().parents[3] / "platform" / "14_workflow_orchestration"     # the WB-Workflow (stage 14): the DoE campaign and the curve GP
if str(PROD) not in sys.path:
    sys.path.insert(0, str(PROD))

from wbpipe import curve_gp as cg  # noqa: E402
from wbpipe import doe as dx  # noqa: E402
from wbpipe.curves import CVCOL, STYLE  # noqa: E402
from wbpipe.paths import RUNS  # noqa: E402
from wbpipe.timing import hms  # noqa: E402

OUT = RUNS / "surrogate"
SET_COL = dict(reference="#000000", screening=CVCOL[0], fill=CVCOL[5], validation=CVCOL[3], test=CVCOL[1], noise=CVCOL[4])
LABEL = dict(a="$a$", b="$b$", gamma="$\\gamma$", h="$h$", e_x="$e_x$", e_y="$e_y$", n_L="$n_L$", n_E="$n_E$", A_f="$A_f$",
             s_W="$s_W$", s_F="$s_F$", h_e="$h_e$", h_t="$h_t$")


def doe(recalculate: bool = False, show_tables: bool = False) -> pd.DataFrame:
    """The designs of the DoE (built once, about 0h00m30s, then read from runs/surrogate/doe.csv), drawn as the projections of
    the samples on pairs of variables, coloured by set."""
    df = dx.load_or_build(OUT / "doe.csv", recalculate=recalculate)
    pairs = [("a", "b"), ("gamma", "h"), ("e_x", "e_y"), ("s_W", "s_F"), ("n_E", "h_e"), ("n_L", "h_t")]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(2, 3, figsize=(10, 6.2))
        for A, (x, y) in zip(ax.ravel(), pairs):
            for s, c in SET_COL.items():
                q = df[df["set"] == s]
                if len(q):
                    j = 0.03 * (np.random.default_rng(0).random(len(q)) - 0.5) if x in ("n_L", "n_E") else 0.0
                    A.scatter(q[x] + j * (df[x].max() - df[x].min()), q[y], s=12 if s != "reference" else 40, c=c, marker="*" if s == "reference" else "o",
                              label=s, alpha=0.85, lw=0)
            A.set_xlabel(LABEL[x]); A.set_ylabel(LABEL[y]); A.grid(alpha=0.25)
        h, l = ax[0, 0].get_legend_handles_labels()
        fig.legend(h, [f"{x} ({int((df['set'] == x).sum())})" for x in l], loc="upper center", ncol=5, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.94)); plt.show()
    if show_tables:
        print(dx.table().to_string(index=False))
        print(df.groupby("set").size().to_string())
    return df


def fit(run: str = "pilot_m7", designs: str | None = None, recalculate: bool = False, folds: int = 5):
    """The curve GP on the FE runs of a wbpipe run (its designs joined with its results), cached in runs/surrogate/<run>/."""
    out = OUT / run
    data = cg.load_run(RUNS / run, Path(designs) if designs else None)
    if (out / "curve_gp.pkl").exists() and not recalculate:
        import json
        model = cg.CurveGP.load(out / "curve_gp.pkl")
        cv = pd.read_csv(out / "cv.csv"); s = json.loads((out / "metrics.json").read_text())
        print(f"curve GP read from {out} (fitted in {hms(s['seconds'])}, {s['n']} runs)")
    else:
        model, cv, s = cg.fit_all(data, out, folds=folds)
    return data, model, cv, s


def fit_doe(recalculate: bool = False, folds: int = 5):
    """The curve GP on the FE campaign of the DoE (wbpipe.doe_fe: python -m wbpipe doe), on the runs on disk so far; cached in
    runs/surrogate/doe_gp/ with the number of runs it saw (a campaign that has added runs since is fitted again)."""
    import json
    from wbpipe import doe_fe
    out = OUT / "doe_gp"
    data = doe_fe.dataset()
    if (out / "curve_gp.pkl").exists() and not recalculate and json.loads((out / "metrics.json").read_text()).get("n_data") == len(data):
        model = cg.CurveGP.load(out / "curve_gp.pkl")
        cv = pd.read_csv(out / "cv.csv"); s = json.loads((out / "metrics.json").read_text())
        print(f"curve GP read from {out} (fitted in {hms(s['seconds'])}, {s['n_data']} runs)")
    else:
        model, cv, s = cg.fit_all(data, out, folds=folds)
        s["n_data"] = len(data); (out / "metrics.json").write_text(json.dumps(s, indent=1, default=float))
    print(data.groupby("set").size().to_string())
    return data, model, cv, s


def plot_cv(data: pd.DataFrame, model: cg.CurveGP, cv: pd.DataFrame, s: dict, n_curves: int = 6):
    """Left: F_max and w_peak of every run against its prediction by GPs that did not see it. Right: FE curves (markers) and the
    surrogate's curve with its 5-95 % band, for the first runs."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13, 4))
        for A, k, u in ((ax[0], "F_max", "kN"), (ax[1], "w_peak", "mm")):
            lo, hi = 0.9 * min(cv[k].min(), cv[k + "_cv"].min()), 1.1 * max(cv[k].max(), cv[k + "_cv"].max())
            A.plot([lo, hi], [lo, hi], color="0.6", lw=0.8, ls="--")
            for m, c in zip(cg.TYPES, CVCOL):
                q = cv[cv["mode"] == m]
                A.scatter(q[k], q[k + "_cv"], s=22, color=c, label=m if len(q) else None)
            name = "F_{\\max}" if k == "F_max" else "w_{\\mathrm{peak}}"
            A.set_xlabel(f"${name}$ FE [{u}]"); A.set_ylabel(f"${name}$ surrogate (CV) [{u}]"); A.set_xlim(lo, hi); A.set_ylim(lo, hi); A.grid(alpha=0.25)
            A.set_title(f"mean error {100 * s[k + '_mape']:.1f} %", fontsize=9)
        ax[0].legend(fontsize=8, frameon=False)
        A = ax[2]
        for j, (_, r) in enumerate(data.head(n_curves).iterrows()):
            c = CVCOL[j % len(CVCOL)]
            p = model.curve(r.to_dict(), w_axis=np.linspace(0, r["w"].max() * 1.05, 200))
            A.fill_between(p["w"], p["F_lo"], p["F_hi"], color=c, alpha=0.15, lw=0)
            A.plot(p["w"], p["F"], color=c, lw=1.4)
            A.plot(r["w"], r["F"], "o", ms=2.5, color=c)
        A.set_xlabel("$w$ [mm]"); A.set_ylabel("$F$ [kN]"); A.grid(alpha=0.25)
        A.set_title("training runs: FE (markers) and the fitted surrogate with its 5–95 % band", fontsize=9)
        fig.tight_layout(); plt.show()


def plot_lengths(model: cg.CurveGP):
    """1 / length of every input in every GP: a long bar = the number changes fast along that input (the input matters)."""
    L = model.lengths()
    with plt.rc_context(STYLE):
        fig, A = plt.subplots(figsize=(1.1 * len(L.columns) + 2, 3))
        w = 0.8 / len(L)
        for j, (name, row) in enumerate(L.iterrows()):
            A.bar(np.arange(len(L.columns)) + j * w, 1.0 / row.to_numpy(), width=w, color=CVCOL[j % len(CVCOL)], label=name)
        A.set_xticks(np.arange(len(L.columns)) + 0.4 - w / 2); A.set_xticklabels([LABEL.get(c, c) for c in L.columns])
        A.set_ylabel("1 / length"); A.grid(alpha=0.25, axis="y"); A.legend(fontsize=7, frameon=False, ncol=4)
        fig.tight_layout(); plt.show()


def predict(model: cg.CurveGP, **design):
    """The curve of one design (inputs not given at WB2.0), its band, F_max with its interval and the failure type."""
    p = model.curve(design)
    with plt.rc_context(STYLE):
        fig, A = plt.subplots(figsize=(5, 3.4))
        A.fill_between(p["w"], p["F_lo"], p["F_hi"], color=CVCOL[0], alpha=0.18, lw=0, label="5–95 %")
        A.plot(p["w"], p["F"], color=CVCOL[0], lw=1.6, label="surrogate")
        A.axhline(p["F_max"], color="0.5", lw=0.7, ls="--")
        t = ", ".join(f"{k} {100 * v:.0f} %" for k, v in sorted(p["types"].items(), key=lambda kv: -kv[1]))
        A.set_title(f"$F_{{\\max}}$ = {p['F_max']:.2f} kN [{p['F_max_lo']:.2f}, {p['F_max_hi']:.2f}], $w_{{\\mathrm{{peak}}}}$ = {p['w_peak']:.1f} mm\n{t}", fontsize=9)
        A.set_xlabel("$w$ [mm]"); A.set_ylabel("$F$ [kN]"); A.grid(alpha=0.25); A.legend(fontsize=8, frameon=False, loc="lower right")
        fig.tight_layout(); plt.show()
    return p
