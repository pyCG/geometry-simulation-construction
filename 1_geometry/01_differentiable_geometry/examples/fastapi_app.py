"""Minimal FastAPI service for the waterbomb module.

Run:  uvicorn examples.fastapi_app:app --reload
GET /module?gamma=0.6&stage=TMSEB -> geometry JSON for any front end.
"""
from fastapi import FastAPI, HTTPException

from waterbomb.symmetric.service import PARAM_SCHEMA, mesh_json

app = FastAPI(title="waterbomb")


@app.get("/params")
def params():
    return {k: {"default": d, "unit": u, "doc": doc}
            for k, (d, u, doc) in PARAM_SCHEMA.items()}


@app.get("/module")
def module(stage: str = "TMSEB", **query: float):
    try:
        return mesh_json(query, stage=stage)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
