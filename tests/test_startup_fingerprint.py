import asyncio
from unittest.mock import Mock

from fastapi import FastAPI

from app.startup import initialize_model
from app.metrics import MODEL_LOADED


def test_startup_fingerprint_match(monkeypatch):

    app = FastAPI()
    model = Mock()
    predictor = Mock()

    loader = Mock(return_value=model)
    verifier = Mock(return_value="valid-fingerprint")

    monkeypatch.setenv("APP_ENV", "development")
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
    assert MODEL_LOADED._value.get() == 0