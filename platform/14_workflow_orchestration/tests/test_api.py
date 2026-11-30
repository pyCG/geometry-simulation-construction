from fastapi.testclient import TestClient

from wbpipe.api import create_app


def test_api(tiny_run):
    out, _ = tiny_run
    c = TestClient(create_app(out / "tiny"))
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["designs"] >= 4
    p = c.post("/predict", json=dict(a=120, b=330, gamma=0.524)).json()
    assert p["M_R_lower"] < p["M_R"] < p["M_R_upper"] and p["in_range"] and p["fesolver"] == h["fesolver"]
    assert abs(p["c"] - 80.0) < 0.05
    far = c.post("/predict", json=dict(a=500, b=600, gamma=0.7)).json()
    assert far["in_range"] is False
    assert c.post("/predict", json=dict(a=120, b=-1, gamma=0.5)).status_code == 422
    assert len(c.get("/front").json()["designs"]) >= 1
