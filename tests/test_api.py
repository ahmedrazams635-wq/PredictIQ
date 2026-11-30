"""API endpoint tests.

NOTE: these require `fastapi` and `httpx`, which could not be installed
in the sandbox this project was built in (no network/package-registry
access was available — see README "Limitations"). pytest.importorskip
means these tests are cleanly SKIPPED rather than failing when those
packages are absent, and will run for real once installed in an
environment with network access (`pip install fastapi httpx uvicorn`).
"""

from __future__ import annotations

import pytest

httpx = pytest.importorskip("httpx")
fastapi_testclient = pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint_reports_model_status(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body


def test_model_info_endpoint_returns_metrics_when_model_present(client):
    response = client.get("/model/info")
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        body = response.json()
        assert "selected_model" in body
        assert "metrics" in body


def test_predict_endpoint_valid_record(client):
    payload = {
        "tenure_months": 4,
        "contract_type": "Month-to-month",
        "internet_service": "Fiber optic",
        "payment_method": "Electronic check",
        "paperless_billing": "Yes",
        "senior_citizen": 0,
        "partner": "No",
        "dependents": "No",
        "tech_support": "No",
        "online_security": "No",
        "streaming_tv": "Yes",
        "monthly_charges": 85.70,
        "total_charges": 420.50,
        "num_support_calls": 4,
        "avg_monthly_gb_usage": 22.5,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        body = response.json()
        assert body["predicted_label"] in ("Yes", "No")


def test_predict_endpoint_invalid_field_type(client):
    payload = {"tenure_months": "not-a-number"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # pydantic validation error


def test_predict_batch_endpoint(client):
    record = {
        "tenure_months": 10,
        "contract_type": "Two year",
        "internet_service": "DSL",
        "payment_method": "Mailed check",
        "paperless_billing": "No",
        "senior_citizen": 0,
        "partner": "Yes",
        "dependents": "Yes",
        "tech_support": "Yes",
        "online_security": "Yes",
        "streaming_tv": "No",
        "monthly_charges": 55.0,
        "total_charges": 550.0,
        "num_support_calls": 1,
        "avg_monthly_gb_usage": 8.0,
    }
    response = client.post("/predict/batch", json={"records": [record, record]})
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        assert len(response.json()["predictions"]) == 2


def test_predict_batch_endpoint_rejects_empty_list(client):
    response = client.post("/predict/batch", json={"records": []})
    assert response.status_code == 400


def test_model_artifact_unavailable_returns_503(monkeypatch, client):
    from app import main as app_main

    monkeypatch.setitem(app_main._state, "model", None)
    response = client.get("/model/info")
    assert response.status_code == 503
