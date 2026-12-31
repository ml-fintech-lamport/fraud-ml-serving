import asyncio
from unittest.mock import Mock

import pytest
from fastapi import FastAPI

from app.startup import initialize_model
from app.metrics import MODEL_LOADED


@pytest.mark.parametrize("environment", ["development", "integration"])
def test_startup_fingerprint_match(monkeypatch, environment):

    app = FastAPI()
    model = Mock()
    predictor = Mock()

    loader = Mock(return_value=model)
    verifier = Mock(return_value="valid-fingerprint")

    monkeypatch.setenv("APP_ENV", environment)
    monkeypatch.setenv("MODEL_URI", "models:/FinTech-Fraud-Xgboost-Candidate/1")
    monkeypatch.setenv(
        "FINGERPRINT_PAYLOAD_PATH",
        "reference.jsonl",
    )

    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr(
        "app.startup.verify_fingerprint", verifier
    )
    monkeypatch.setattr(
        "app.startup.Predictor",
        Mock(return_value=predictor),
    )

    asyncio.run(initialize_model(app))

    verifier.assert_called_once_with(
        model, "reference.jsonl"
    )

    assert app.state.predictor is predictor
    assert not app.state.initialization_failed
    assert MODEL_LOADED._value.get() == 1


def test_startup_fingerprint_mismatch(monkeypatch):

    app = FastAPI()

    loader = Mock(return_value=Mock())

    verifier = Mock(
        side_effect=ValueError("Model fingerprint mismatch")
    )

    predictor = Mock()

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv(
        "FINGERPRINT_PAYLOAD_PATH",
        "reference.jsonl",
    )

    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr(
        "app.startup.verify_fingerprint", verifier
    )
    monkeypatch.setattr("app.startup.Predictor", predictor)

    asyncio.run(initialize_model(app))

    assert loader.call_count == 1
    assert verifier.call_count == 1
    predictor.assert_not_called()

    assert app.state.predictor is None
    assert app.state.initialization_failed
    assert MODEL_LOADED._value.get() == 0


def test_startup_missing_reference_file(monkeypatch):

    app = FastAPI()

    loader = Mock(return_value=Mock())

    verifier = Mock(
        side_effect=FileNotFoundError("Reference missing")
    )

    predictor = Mock()

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv(
        "FINGERPRINT_PAYLOAD_PATH",
        "missing.jsonl",
    )

    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr(
        "app.startup.verify_fingerprint", verifier
    )
    monkeypatch.setattr("app.startup.Predictor", predictor)

    asyncio.run(initialize_model(app))

    assert loader.call_count == 1
    assert verifier.call_count == 1
    predictor.assert_not_called()

    assert app.state.predictor is None
    assert app.state.initialization_failed
    assert MODEL_LOADED._value.get() == 0


def test_registry_missing_fingerprint_never_loads(monkeypatch):
    app = FastAPI()
    loader = Mock()
    monkeypatch.setenv("MODEL_URI", "models:/FinTech-Fraud-Xgboost-Candidate/1")
    monkeypatch.setattr("app.startup.load_model", loader)
    asyncio.run(initialize_model(app))
    loader.assert_not_called()
    assert app.state.predictor is None
    assert app.state.initialization_failed
    assert MODEL_LOADED._value.get() == 0


def test_fingerprint_failure_is_not_retried_even_for_timeout(monkeypatch):
    app = FastAPI()
    loader = Mock(return_value=Mock())
    verifier = Mock(side_effect=TimeoutError("verification failed"))
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "reference.jsonl")
    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr("app.startup.verify_fingerprint", verifier)
    asyncio.run(initialize_model(app))
    assert loader.call_count == verifier.call_count == 1
    assert app.state.initialization_failed
    assert MODEL_LOADED._value.get() == 0


def test_cancellation_during_verification_never_publishes_predictor(monkeypatch):
    app = FastAPI()
    predictor = Mock()
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "reference.jsonl")
    monkeypatch.setattr("app.startup.load_model", Mock(return_value=Mock()))
    monkeypatch.setattr("app.startup.Predictor", predictor)
    monkeypatch.setattr(
        "app.startup.verify_fingerprint", Mock(side_effect=asyncio.CancelledError),
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(initialize_model(app))
    predictor.assert_not_called()
    assert app.state.predictor is None
    assert app.state.settings is None
    assert not app.state.initialization_failed
    assert MODEL_LOADED._value.get() == 0
