"""Automated pytest unit tests for the SA Fuel Forecasting FastAPI service."""

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "brent_lag1": 78.5,
    "usdzar_lag1": 18.25,
    "zar_per_bbl_lag1": 1432.6,
    "brent_mom_pct_lag1": 2.4,
    "usdzar_mom_pct_lag1": 1.1,
    "zar_per_bbl_diff_lag1": 48.5,
    "brent_roll3_mean": 76.8,
    "usdzar_roll3_mean": 18.10,
    "zar_per_bbl_roll3_mean": 1390.1,
    "zar_per_bbl_roll6_mean": 1375.0,
    "brent_volatility_lag1": 2.1,
    "usdzar_volatility_lag1": 0.22,
    "zar_per_bbl_roll3_std": 45.0,
    "fuel_change_lag1": 25.0,
    "month_sin": 0.5,
    "month_cos": 0.866,
}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] == "True"


def test_model_info_endpoint():
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert "metrics" in body
    assert "feature_cols" in body


def test_predict_valid_payload():
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["predicted_change_cents"], float)
    assert body["direction"] in {"INCREASE", "DECREASE", "UNCHANGED"}
    assert "shap_breakdown" in body
    assert len(body["shap_breakdown"]) == 16


def test_predict_rejects_invalid_negative_brent():
    bad_payload = VALID_PAYLOAD.copy()
    bad_payload["brent_lag1"] = -50.0  # Invalid: Brent Crude cannot be negative
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422