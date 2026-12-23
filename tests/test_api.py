from fastapi.testclient import TestClient

import serving.app as serving_app
from serving.app import app
from src.predictor import Prediction


class MockPredictor:
    threshold = 0.38
    model_version = "test-model"

    def __init__(self, *args, **kwargs):
        self.last_payload = None

    def predict(self, payload):
        self.last_payload = payload
        return Prediction(
            fraud_probability=0.91,
            is_fraud=True,
            threshold=self.threshold,
            model_version=self.model_version,
        )


def _valid_payload() -> dict:
    return {
        "timestamp": "2026-05-01T02:30:00Z",
        "amount": 200.0,
        "currency": "USD",
        "account_age_days": 120,
        "failed_attempts_1h": 1,
        "distance_from_home_km": 10.5,
        "kyc_verified": 1,
        "is_new_device": 0,
        "is_vpn_or_proxy": 0,
        "is_international": 0,
        "merchant_category": "electronics",
        "payment_method": "credit_card",
        "entry_mode": "chip",
        "user_home_country": "US",
        "device_type": "ios",
        "ip_country": "US",
    }


def test_health_reports_model_loaded(monkeypatch):
    monkeypatch.setattr(serving_app, "FraudPredictor", MockPredictor)
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test-model"


def test_predict_returns_schema_and_uses_predictor(monkeypatch):
    monkeypatch.setattr(serving_app, "FraudPredictor", MockPredictor)
    with TestClient(app) as client:
        # grab the mock instance created by lifespan
        mock = client.app.state.predictor
        resp = client.post("/predict", json=_valid_payload())

    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "fraud_probability": 0.91,
        "is_fraud": True,
        "threshold": 0.38,
        "model_version": "test-model",
    }
    assert mock.last_payload["currency"] == "USD"
    assert "time_since_last_tx_sec" in mock.last_payload


def test_predict_rejects_invalid_payload(monkeypatch):
    monkeypatch.setattr(serving_app, "FraudPredictor", MockPredictor)
    bad = _valid_payload()
    bad.pop("currency")
    with TestClient(app) as client:
        resp = client.post("/predict", json=bad)
    assert resp.status_code == 422
