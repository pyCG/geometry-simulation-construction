"""The surrogate of a run behind an HTTP API (FastAPI), for the pages and tools that ask "what does this design carry".

    python -m wbpipe serve runs/pilot_m7          # http://127.0.0.1:8790/docs

GET  /health        run name, solver version, number of FE designs, the error of the surrogate
POST /predict       {"a": 120, "b": 330, "gamma": 0.524} -> M_R with its conformal interval, GWP, cost, c, span, and
                    in_range: false when the design is outside the sampled space (the interval holds only inside it)
GET  /front         the Pareto front of the run
Every answer carries the run and the fesolver hash, so a number can be traced to the code and data that made it.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .design import c_from_a_gamma
from .mdo import area_volume_span, gwp_cost


class DesignIn(BaseModel):
    a: float = Field(gt=0, description="mm")
    b: float = Field(gt=0, description="mm")
    gamma: float = Field(gt=0, lt=np.pi / 2, description="rad")


class Prediction(BaseModel):
    a: float; b: float; gamma: float; c: float; span_m: float
    M_R: float; M_R_lower: float; M_R_upper: float; coverage: float
    gwp: float; cost: float
    in_range: bool
    run: str; fesolver: str


def create_app(run_dir: Path) -> FastAPI:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    with open(run_dir / "mdo" / "surrogate.pkl", "rb") as f:
        sur = pickle.load(f)
    metrics = json.loads((run_dir / "mdo" / "metrics.json").read_text())
    front = pd.read_csv(run_dir / "mdo" / "front.csv")
    ident = dict(run=manifest["run"], fesolver=manifest["fesolver"])
    app = FastAPI(title=f"wbpipe surrogate, run {manifest['run']}", version=manifest["wbpipe"])

    @app.get("/health")
    def health():
        return dict(status="ok", **ident, designs=metrics["n"], r2_cv=metrics["r2_cv"], interval_factor=metrics["interval_factor"],
                    bounds=dict(zip(("a", "b", "gamma"), zip(sur.lo.tolist(), sur.hi.tolist()))))

    @app.post("/predict", response_model=Prediction)
    def predict(d: DesignIn):
        X = np.array([[d.a, d.b, d.gamma]])
        area, vol, span = area_volume_span(X[:, 0], X[:, 1], X[:, 2], **sur.fixed)
        if not span[0] > 0:
            raise HTTPException(422, "the module does not close: b too short for a and gamma")
        p = sur.predict(X)
        g, c = gwp_cost(area, vol)
        return Prediction(a=d.a, b=d.b, gamma=d.gamma, c=float(c_from_a_gamma(d.a, d.gamma)), span_m=float(span[0]),
                          M_R=float(p["M_R"][0]), M_R_lower=float(p["lower"][0]), M_R_upper=float(p["upper"][0]),
                          coverage=1 - sur.alpha, gwp=float(g[0]), cost=float(c[0]), in_range=bool(p["in_range"][0]), **ident)

    @app.get("/front")
    def get_front():
        return dict(**ident, designs=front.to_dict("records"))

    return app
