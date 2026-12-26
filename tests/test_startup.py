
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


def test_model_loading_failure(monkeypatch, payload):
    monkeypatch.setattr(
        "app.startup.load_model",
        Mock(side_effect=RuntimeError("MLflow unavailable")),
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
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
