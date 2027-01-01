
import time
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model_loader import EXPECTED_FEATURES


@pytest.fixture(autouse=True)
def configure_environment(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("MODEL_URI", "./models")
    monkeypatch.setenv("MODEL_VERSION", "1")
    monkeypatch.setenv("PREDICTION_THRESHOLD", "0.5")
    monkeypatch.setenv("INFERENCE_THREADS", "1")


@pytest.fixture
def payload():
    return {
        "transaction_id": "TX-001",
        "features": {
            name: 0.5 for name in EXPECTED_FEATURES
        },
    }


def fake_model():
    model = Mock()
    model.predict_proba.return_value = np.array(
        [[0.2, 0.8]]
    )

    model.calibrated_classifiers_ = []

    for probability in [0.7, 0.8, 0.9]:
        member = Mock()
        member.predict_proba.return_value = np.array(
            [[1 - probability, probability]]
        )
        model.calibrated_classifiers_.append(member)

    return model


def test_non_blocking_model_loading(monkeypatch, payload):
    loading_started = Event()
    release_loading = Event()

    def slow_load(settings):
        loading_started.set()

        if not release_loading.wait(timeout=10):
            raise TimeoutError("Test loading timeout")

        return fake_model()

    monkeypatch.setattr(
        "app.startup.load_model",
        slow_load,
    )

    with TestClient(app) as client:
        try:
            assert loading_started.wait(timeout=5)

            assert client.get("/health").status_code == 200
            assert client.get("/ready").status_code == 503

            response = client.post("/predict", json=payload)
            assert response.status_code == 503

            metrics = client.get("/metrics")
            assert "ml_model_loaded 0.0" in metrics.text

            release_loading.set()

            deadline = time.monotonic() + 5

            while time.monotonic() < deadline:
                if client.get("/ready").status_code == 200:
                    break
                time.sleep(0.01)
            else:
                pytest.fail("Model did not become ready")

            assert client.get("/health").status_code == 200

            response = client.post("/predict", json=payload)
            assert response.status_code == 200

            metrics = client.get("/metrics")
            assert "ml_model_loaded 1.0" in metrics.text

        finally:
            release_loading.set()


@pytest.mark.parametrize("error", [RuntimeError("permanent initialization failure"), ValueError("unsafe model artifact")])
def test_model_loading_failure(monkeypatch, payload, error):
    monkeypatch.setattr(
        "app.startup.load_model",
        Mock(side_effect=error),
    )

    with TestClient(app) as client:
        deadline = time.monotonic() + 5
        while client.get("/health").status_code == 200:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert client.get("/health").status_code == 503
        assert client.get("/ready").status_code == 503

        response = client.post(
            "/predict",
            json=payload,
            headers={"X-Trace-Id": "unavailable-test"},
        )

        assert response.status_code == 503
        assert response.json()["detail"] == "Model is not loaded"
        assert response.headers["X-Trace-Id"] == "unavailable-test"

        metrics = client.get("/metrics")
        assert "ml_model_loaded 0.0" in metrics.text


def test_temporary_registry_failure_preserves_liveness(monkeypatch, payload):
    failed = Event()

    def offline(settings):
        failed.set()
        raise ConnectionError("offline registry")

    loader = Mock(side_effect=offline)
    monkeypatch.setenv("APP_ENV", "integration")
    monkeypatch.setenv("MODEL_URI", "models:/FinTech-Fraud-Xgboost-Candidate/1")
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "reference.jsonl")
    monkeypatch.setenv("MODEL_LOAD_RETRY_DELAY", "60")
    monkeypatch.setattr("app.startup.load_model", loader)
    with TestClient(app) as client:
        assert failed.wait(timeout=5)
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json=payload).status_code == 503
        assert "ml_model_loaded 0.0" in client.get("/metrics").text
        assert loader.call_count == 1


@pytest.mark.parametrize("error", [
    ValueError("Model fingerprint mismatch: sensitive details"),
    FileNotFoundError("private/reference/path"),
])
def test_fingerprint_failure_latches_unhealthy_state(monkeypatch, payload, error):
    loader = Mock(return_value=fake_model())
    verifier = Mock(side_effect=error)
    monkeypatch.setenv("MODEL_URI", "models:/FinTech-Fraud-Xgboost-Candidate/1")
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "reference.jsonl")
    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr("app.startup.verify_fingerprint", verifier)
    with TestClient(app) as client:
        deadline = time.monotonic() + 5
        while client.get("/health").status_code == 200:
            assert time.monotonic() < deadline, "Terminal failure did not affect liveness"
            time.sleep(0.01)
        for _ in range(3):
            response = client.get("/health")
            assert response.status_code == 503
            assert response.json() == {"detail": "Model initialization failed; operator intervention required"}
            assert client.get("/ready").status_code == 503
            assert client.post("/predict", json=payload).status_code == 503
        assert "ml_model_loaded 0.0" in client.get("/metrics").text
        assert loader.call_count == verifier.call_count == 1


def test_registry_is_not_ready_until_fingerprint_succeeds(monkeypatch):
    verifying = Event()
    release = Event()

    def verify(model, path):
        verifying.set()
        assert release.wait(timeout=10)

    monkeypatch.setenv("MODEL_URI", "models:/FinTech-Fraud-Xgboost-Candidate/1")
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "reference.jsonl")
    monkeypatch.setattr("app.startup.load_model", Mock(return_value=fake_model()))
    monkeypatch.setattr("app.startup.verify_fingerprint", verify)
    with TestClient(app) as client:
        try:
            assert verifying.wait(timeout=5)
            assert client.get("/health").status_code == 200
            assert client.get("/ready").status_code == 503
            assert "ml_model_loaded 0.0" in client.get("/metrics").text
            release.set()
            deadline = time.monotonic() + 5
            while client.get("/ready").status_code != 200:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert "ml_model_loaded 1.0" in client.get("/metrics").text
        finally:
            release.set()


def test_production_approval_denial_is_terminal(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("MODEL_URI", "models:/FinTech-Fraud-Xgboost-Candidate/1")
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "reference.jsonl")
    loader = Mock(side_effect=ValueError("Model version is not approved for production"))
    verifier = Mock()
    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr("app.startup.verify_fingerprint", verifier)
    with TestClient(app) as client:
        deadline = time.monotonic() + 5
        while client.get("/health").status_code == 200:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert client.get("/ready").status_code == 503
        assert loader.call_count == 1
        verifier.assert_not_called()
