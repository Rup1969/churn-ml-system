"""End-to-end API tests using FastAPI's TestClient (no server needed)."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.app import app

SAMPLE = json.loads(
    (Path(__file__).resolve().parents[1] / "examples" / "sample_request.json")
    .read_text())["customers"][0]


@pytest.fixture
def client():
    with TestClient(app) as c:          # runs startup: loads both models
        yield c


def post(client, customers):
    return client.post("/predict", json={"customers": customers})


def test_health_ok(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["primary_model_loaded"] and body["fallback_model_loaded"]


def test_predict_valid(client):
    r = post(client, [SAMPLE])
    assert r.status_code == 200
    body = r.json()
    p = body["predictions"][0]
    assert body["model_used"] == "primary"
    assert 0.0 <= p["churn_probability"] <= 1.0
    assert p["churn_prediction"] == int(p["churn_probability"] >= body["threshold"])
    assert p["customerID"] == SAMPLE["customerID"]


def test_batch_keeps_ids_and_order(client):
    batch = [{**SAMPLE, "customerID": f"C{i}"} for i in range(50)]
    preds = post(client, batch).json()["predictions"]
    assert [p["customerID"] for p in preds] == [f"C{i}" for i in range(50)]


def test_prediction_is_deterministic(client):
    a = post(client, [SAMPLE]).json()["predictions"][0]["churn_probability"]
    b = post(client, [SAMPLE]).json()["predictions"][0]["churn_probability"]
    assert a == b


def test_missing_value_warns(client):
    p = post(client, [{**SAMPLE, "TotalCharges": None}]).json()["predictions"][0]
    assert any("TotalCharges missing" in w for w in p["warnings"])


def test_unseen_category_warns(client):
    p = post(client, [{**SAMPLE, "Contract": "Ten-year"}]).json()["predictions"][0]
    assert any("unseen category Contract" in w for w in p["warnings"])


def test_malformed_payload_returns_422(client):
    assert post(client, [{**SAMPLE, "tenure": -5}]).status_code == 422
    r = client.post("/predict", content="{broken",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_fallback_when_primary_fails(client, monkeypatch):
    monkeypatch.setenv("SIMULATE_MODEL_FAILURE", "1")
    body = post(client, [SAMPLE]).json()
    assert body["model_used"] == "fallback_baseline"
    meta = json.loads((Path(__file__).resolve().parents[1] / "artifacts"
                       / "metadata.json").read_text())
    assert body["threshold"] == meta["baseline_threshold"]
    assert 0.0 <= body["predictions"][0]["churn_probability"] <= 1.0


def test_503_when_no_model(client, monkeypatch):
    from serving import app as app_module
    monkeypatch.setitem(app_module.state, "primary", None)
    monkeypatch.setitem(app_module.state, "fallback", None)
    assert post(client, [SAMPLE]).status_code == 503
    assert client.get("/health").json()["status"] == "down"
