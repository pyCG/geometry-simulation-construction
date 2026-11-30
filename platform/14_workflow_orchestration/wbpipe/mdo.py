"""Stage 3, MDO: surrogate of the capacity, its honest error, and the Pareto front capacity / GWP / cost.

1. Dataset: designs (geometry stage) joined with the FE results (solver stage); failed designs are listed and left out.
   Capacity M_R = F L / 4 [kNm] with F the solver response (F_max, or F_cr for the linear smoke run) and L the span.
2. Surrogate: Gaussian process on (a, b, gamma) scaled to the unit cube, target log M_R (positive, relative errors),
   Matern 5/2 kernel with one length per variable and a white-noise term (the solver's noise floor), hyperparameters by
   maximum likelihood. Smooth by construction, no plateaus (12_MDO rule: no tree ensembles).
3. Error: k-fold cross-validation, every design predicted by a model that has not seen it: R^2, RMSE, max error.
4. Interval: split-conformal on the out-of-fold residuals (CV+ form): q = the ceil((n+1)(1-alpha))-th smallest
   |log M_R - log M_R_hat|; [M_hat e^-q, M_hat e^q] covers a new design of the same space with probability >= 1 - alpha,
   whatever the model. With n < 1/alpha - 1 designs q is the largest residual (stated in the report).
5. GWP and cost in closed form from the flat area and the volume, coefficients of 12_MDO (0000_MAIN_CONTROL).
6. NSGA-II (pymoo): maximise M_R (the lower interval bound by default, so the front holds what the interval guarantees),
   minimise GWP and cost, inside the bounds of the design space.
"""
from __future__ import annotations

import json
import math
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold

from .config import PipelineConfig
from .design import c_from_a_gamma

FEATURES = ["a", "b", "gamma"]
GWP_CONCRETE_PER_L, GWP_CARBON_PER_M2 = 0.6, 8.34          # kg CO2-eq per litre of concrete and per m^2 of textile (12_MDO)
COST_CONCRETE_PER_L, COST_CARBON_PER_M2 = 5.7, 30.0        # EUR per litre and per m^2 (12_MDO)


def gwp_cost(area_m2, volume_l):
    return (GWP_CONCRETE_PER_L * volume_l + GWP_CARBON_PER_M2 * area_m2,
            COST_CONCRETE_PER_L * volume_l + COST_CARBON_PER_M2 * area_m2)


def area_volume_span(a, b, gamma, e_x, e_y, h):
    """Vectorised geometry.flat_area_volume_span (12_MDO pareto_common.geometry)."""
    c = c_from_a_gamma(a, gamma)
    ef = h / (c * np.cos(gamma))
    area_mm2 = 4 * (a * (1 + ef) + c + 2 * e_x) * (b * (1 + ef) + e_y)
    sq = b ** 2 - a ** 2 * np.tan(np.pi / 4 - gamma / 2) ** 2
    return area_mm2 * 1e-6, area_mm2 * h * 1e-6, (2 * e_y + 2 * np.sqrt(np.clip(sq, 0, None))) / 1000.0


class Surrogate:
    """GP on log M_R with a conformal interval; pickled to disk, loaded by the API."""

    def __init__(self, lo, hi, alpha, fixed):
        self.lo, self.hi, self.alpha, self.fixed = np.asarray(lo, float), np.asarray(hi, float), alpha, dict(fixed)
        self.gp, self.q, self.n = None, None, 0

    def _u(self, X):
        return (np.asarray(X, float) - self.lo) / (self.hi - self.lo)

    @staticmethod
    def _gp(seed):
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=[0.5, 0.5, 0.5], length_scale_bounds=(0.05, 20.0), nu=2.5) \
            + WhiteKernel(1e-4, (1e-8, 1e-1))
        return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=4, random_state=seed)

    def fit(self, X, y, seed=1):
        with warnings.catch_warnings():               # few designs: a length or the noise at its bound is expected, not an error
            warnings.simplefilter("ignore", category=UserWarning)
            from sklearn.exceptions import ConvergenceWarning
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            self.gp = self._gp(seed).fit(self._u(X), np.log(y))
        self.n = len(y)
        return self

    def mean(self, X):
        return np.exp(self.gp.predict(self._u(X)))

    def predict(self, X) -> dict:
        mu, sd = self.gp.predict(self._u(X), return_std=True)
        u = self._u(X)
        return dict(M_R=np.exp(mu), lower=np.exp(mu - self.q), upper=np.exp(mu + self.q), gp_std=sd,
                    in_range=np.all((u >= -1e-9) & (u <= 1 + 1e-9), axis=1))


def conformal_q(abs_res, alpha):
    n = len(abs_res)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(np.sort(abs_res)[min(k, n) - 1]), k > n


def run_stage(cfg: PipelineConfig, geometry_csv: Path, solver_json: Path, stage_dir: Path, log=print) -> dict:
    t0 = time.time()
    stage_dir.mkdir(parents=True, exist_ok=True)
    geo = pd.read_csv(geometry_csv)
    res = pd.DataFrame(json.loads(solver_json.read_text()))
    from .failure import classify
    res["failure"] = [classify(r)["mode"] for r in json.loads(solver_json.read_text())]
    cols = [c for c in ("uid", "ok", "F_kN", "w_mm", "seconds", "error", "step_Fmax", "steps_run", "last_equilibrium", "failure") if c in res]
    df = geo.merge(res[cols], on="uid", how="left")
    # F_max at the last step = the load still rises at the imposed deflection: a lower bound of the capacity, not its peak
    df["peak_reached"] = (df["step_Fmax"] < cfg.solver.n_steps) if "step_Fmax" in df else False
    df["gwp"], df["cost"] = gwp_cost(df["area_m2"], df["volume_l"])
    ok = df[(df["valid"]) & (df["ok"] == True)].copy()                    # noqa: E712 (pandas bool column)
    ok["M_R"] = ok["F_kN"] * ok["span_m"] / 4.0
    df = df.merge(ok[["uid", "M_R"]], on="uid", how="left")
    df.to_csv(stage_dir / "dataset.csv", index=False)
    if len(ok) < 4:
        raise RuntimeError(f"only {len(ok)} designs with a result, the surrogate needs at least 4")
    X, y = ok[FEATURES].to_numpy(float), ok["M_R"].to_numpy(float)
    sp = cfg.design
    lo, hi = [sp.a.lo, sp.b.lo, sp.gamma.lo], [sp.a.hi, sp.b.hi, sp.gamma.hi]
    fixed = dict(e_x=sp.e_x, e_y=sp.e_y, h=sp.h)
    m = cfg.mdo

    # cross-validation: every design predicted by a model fitted without it
    oof = np.zeros(len(y))
    for tr, te in KFold(n_splits=min(m.folds, len(y)), shuffle=True, random_state=m.seed).split(X):
        s = Surrogate(lo, hi, m.alpha, fixed).fit(X[tr], y[tr], m.seed)
        oof[te] = s.mean(X[te])
    r = np.log(y) - np.log(oof)
    q, capped = conformal_q(np.abs(r), m.alpha)
    ss = np.sum((y - y.mean()) ** 2)
    metrics = dict(n=int(len(y)), n_peak_reached=int(ok["uid"].isin(df.loc[df["peak_reached"] == True, "uid"]).sum()), n_failed=int((~df["uid"].isin(ok["uid"])).sum()), r2_cv=float(1 - np.sum((y - oof) ** 2) / ss) if ss > 0 else float("nan"),
                   rmse_cv=float(np.sqrt(np.mean((y - oof) ** 2))), max_rel_err_cv=float(np.max(np.abs(y / oof - 1))),
                   alpha=m.alpha, q_log=q, interval_factor=float(np.exp(q)), q_is_max_residual=bool(capped))
    ok = ok.assign(M_R_cv=oof)
    ok[["uid"] + FEATURES + ["M_R", "M_R_cv"]].to_csv(stage_dir / "cv.csv", index=False)

    sur = Surrogate(lo, hi, m.alpha, fixed).fit(X, y, m.seed)
    sur.q = q
    metrics["kernel"] = str(sur.gp.kernel_)
    with open(stage_dir / "surrogate.pkl", "wb") as f:
        pickle.dump(sur, f)
    log(f"mdo: GP on {len(y)} designs, CV R2 {metrics['r2_cv']:.3f}, RMSE {metrics['rmse_cv']:.3g} kNm, "
        f"interval x/÷ {metrics['interval_factor']:.3f} at {1 - m.alpha:.0%}")

    # NSGA-II
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=3, n_obj=3, xl=np.array(lo), xu=np.array(hi))

        def _evaluate(self, Xp, out, *a, **k):
            p = sur.predict(Xp)
            cap = p["lower"] if m.capacity_from == "lower" else p["M_R"]
            area, vol, _ = area_volume_span(Xp[:, 0], Xp[:, 1], Xp[:, 2], **fixed)
            g, c = gwp_cost(area, vol)
            out["F"] = np.column_stack([-cap, g, c])

    res = minimize(P(), NSGA2(pop_size=m.pop_size), ("n_gen", m.n_gen), seed=m.seed, verbose=False, save_history=False)
    Xf = np.atleast_2d(res.X)
    p = sur.predict(Xf)
    area, vol, span = area_volume_span(Xf[:, 0], Xf[:, 1], Xf[:, 2], **fixed)
    g, c = gwp_cost(area, vol)
    front = pd.DataFrame(dict(a=Xf[:, 0], b=Xf[:, 1], gamma=Xf[:, 2], c=c_from_a_gamma(Xf[:, 0], Xf[:, 2]), M_R=p["M_R"], M_R_lower=p["lower"],
                              M_R_upper=p["upper"], gwp=g, cost=c, span_m=span)).sort_values("gwp").reset_index(drop=True)
    front.to_csv(stage_dir / "front.csv", index=False)
    metrics.update(front_size=int(len(front)), seconds=round(time.time() - t0, 1))
    (stage_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(f"mdo: front of {len(front)} designs, M_R {front['M_R_lower'].min():.3g}-{front['M_R_lower'].max():.3g} kNm (lower bound), "
        f"GWP {front['gwp'].min():.3g}-{front['gwp'].max():.3g} kg CO2-eq")
    return metrics
