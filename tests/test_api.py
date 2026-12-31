
import time
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model_loader import EXPECTED_FEATURES


@pytest.fixture
def payload():
    return {
        "transaction_id": "TX-001",
        "features": {
            name: 0.5 for name in EXPECTED_FEATURES
        },
    }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("MODEL_URI", "./models")
    monkeypatch.setenv("MODEL_VERSION", "1")
    monkeypatch.setenv("PREDICTION_THRESHOLD", "0.5")
    monkeypatch.setenv("INFERENCE_THREADS", "1")

    model = Mock()
    model.predict_proba.return_value = np.array(
        [[0.2, 0.8]]
    )

    members = []

    for probability in [0.7, 0.8, 0.9]:
        member = Mock()
        member.predict_proba.return_value = np.array(
            [[1 - probability, probability]]
        )
        members.append(member)

    model.calibrated_classifiers_ = members

    monkeypatch.setattr(
        "app.startup.load_model",
        Mock(return_value=model),
    )

    with TestClient(app) as test_client:
        deadline = time.monotonic() + 5

        while time.monotonic() < deadline:
            if test_client.get("/ready").status_code == 200:
                break
            time.sleep(0.01)
        else:
            pytest.fail("Model did not become ready")

        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "UP"}


def test_ready(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["model_version"] == "1"


def test_predict(client, payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["transaction_id"] == "TX-001"
    assert data["prediction"] == 1
    assert data["probability"] == pytest.approx(0.8)
    assert data["uncertainty"] == pytest.approx(
        2 * np.std([0.7, 0.8, 0.9])
    )
    assert data["model_version"] == "1"
    assert data["inference_ms"] >= 0


def test_predict_missing_feature(client, payload):
    payload["features"].pop("V1")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_extra_feature(client, payload):
    payload["features"]["Class"] = 1

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_transaction_id(client, payload):
    payload["transaction_id"] = "TX 001"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_trace_id_preserved(client, payload):
    response = client.post(
        "/predict",
        json=payload,
        headers={"X-Trace-Id": "trace-test-001"},
    )

    assert response.status_code == 200
    assert response.headers["X-Trace-Id"] == "trace-test-001"


def test_trace_id_generated(client):
    response = client.get("/health")

    assert response.headers.get("X-Trace-Id")


def test_invalid_trace_id_replaced(client):
    response = client.get(
        "/health",
        headers={"X-Trace-Id": "invalid trace id"},
    )

    assert response.headers["X-Trace-Id"] != "invalid trace id"


def test_trace_id_on_validation_error(client, payload):
    payload["features"].pop("V1")

    response = client.post(
        "/predict",
        json=payload,
        headers={"X-Trace-Id": "trace-error-001"},
    )

    assert response.status_code == 422
    assert response.headers["X-Trace-Id"] == "trace-error-001"


def test_metrics(client, payload):
    prediction = client.post("/predict", json=payload)
    assert prediction.status_code == 200

    response = client.get("/metrics")

    assert response.status_code == 200
    assert 'ml_predictions_total{outcome="success"}' in response.text
    assert "ml_inference_seconds_count" in response.text
    assert "ml_uncertainty_count" in response.text
    assert "ml_model_loaded 1.0" in response.text


def test_validation_contract_does_not_expose_feature_values(client, payload):
    submitted_secret = "submitted-secret-value-123"
    payload["features"]["V1"] = submitted_secret
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": [{
        "loc": ["body", "features"],
        "type": "value_error",
        "msg": "Invalid request value",
    }]}
    assert submitted_secret not in response.text


def test_validation_redacts_unknown_field_names(client, payload):
    payload["sensitive-submitted-field-name"] = "submitted-secret-value"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"] == [{
        "loc": ["body", "<field>"],
        "type": "extra_forbidden",
        "msg": "Invalid request value",
    }]
    assert "sensitive-submitted-field-name" not in response.text
    assert "submitted-secret-value" not in response.text


def test_malformed_json_has_safe_validation_contract(client):
    response = client.post(
        "/predict", content='{"features": submitted-secret}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    for error in response.json()["detail"]:
        assert set(error) == {"loc", "type", "msg"}
        assert error["type"] == "json_invalid"
        assert error["msg"] == "Invalid request value"
    assert "submitted-secret" not in response.text
