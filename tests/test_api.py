"""Integration tests for FastAPI endpoints, schemas, and dashboard UI."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_metadata_endpoints(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "healthy"
    assert body["models_loaded"] is True

    meta = client.get("/api/metadata")
    assert meta.status_code == 200
    meta_body = meta.json()
    assert meta_body["model_metadata"]["crop"]["n_classes"] == 22
    assert meta_body["model_metadata"]["fertilizer"]["n_classes"] == 7


def test_ui_dashboard_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AgroSense AI" in resp.text


def test_crop_prediction_endpoint_valid_and_invalid(client: TestClient) -> None:
    ok = client.post(
        "/api/predict/crop",
        json={
            "N": 90,
            "P": 42,
            "K": 43,
            "temperature": 20.9,
            "humidity": 82.0,
            "ph": 6.5,
            "rainfall": 202.9,
        },
    )
    assert ok.status_code == 200
    assert ok.json()["recommended_crop"] == "Rice"

    bad = client.post(
        "/api/predict/crop",
        json={
            "N": -5,
            "P": 42,
            "K": 43,
            "temperature": 20.9,
            "humidity": 82.0,
            "ph": 6.5,
            "rainfall": 202.9,
        },
    )
    assert bad.status_code == 422


def test_fertilizer_and_combined_endpoints(client: TestClient) -> None:
    fert = client.post(
        "/api/predict/fertilizer",
        json={
            "Temperature": 29,
            "Humidity": 52,
            "Moisture": 45,
            "Soil Type": "Loamy",
            "Crop Type": "Sugarcane",
            "Nitrogen": 12,
            "Potassium": 0,
            "Phosphorous": 36,
        },
    )
    assert fert.status_code == 200
    assert fert.json()["recommended_fertilizer"] == "DAP"

    combined = client.post(
        "/api/predict/combined",
        json={
            "N": 90,
            "P": 42,
            "K": 43,
            "temperature": 22.0,
            "humidity": 82.0,
            "ph": 6.4,
            "rainfall": 215.0,
            "soil_type": "Clayey",
            "moisture": 48.0,
        },
    )
    assert combined.status_code == 200
    data = combined.json()
    assert data["crop_recommendation"]["recommended_crop"] == "Rice"
    assert data["mapped_fertilizer_crop_type"] == "Paddy"
    assert data["fertilizer_recommendation"]["recommended_fertilizer"]


def test_batch_csv_endpoint_valid_and_rejects_non_csv(client: TestClient) -> None:
    csv_bytes = (
        b"N,P,K,temperature,humidity,ph,rainfall\n"
        b"90,42,43,20.9,82.0,6.5,202.9\n"
        b"107,34,32,26.8,66.4,6.8,177.8\n"
    )
    ok = client.post(
        "/api/predict/batch",
        data={"mode": "crop"},
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
    )
    assert ok.status_code == 200
    assert ok.json()["total_rows"] == 2

    bad_ext = client.post(
        "/api/predict/batch",
        data={"mode": "crop"},
        files={"file": ("bad.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400
