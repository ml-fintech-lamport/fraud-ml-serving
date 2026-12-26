import asyncio
from unittest.mock import Mock, AsyncMock

from fastapi import FastAPI

from app.startup import initialize_model
from app.metrics import MODEL_LOADED


def test_recovery_after_temporary_failure(monkeypatch):

    app = FastAPI()
    model = Mock()
    predictor = Mock()

    loader = Mock(side_effect=[
        ConnectionError("Server unavailable"),
        TimeoutError("Connection timeout"),
        model,
    ])

    sleep = AsyncMock()

    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr(
        "app.startup.Predictor",
        Mock(return_value=predictor),
    )
    monkeypatch.setattr("app.startup.asyncio.sleep", sleep)

    monkeypatch.setenv("MODEL_LOAD_MAX_ATTEMPTS", "5")
    monkeypatch.setenv("MODEL_LOAD_RETRY_DELAY", "5")

    asyncio.run(initialize_model(app))

    assert loader.call_count == 3
    assert sleep.await_count == 2
    assert sleep.await_args_list[0].args == (5.0,)
    assert sleep.await_args_list[1].args == (10.0,)
    assert app.state.predictor is predictor
    assert MODEL_LOADED._value.get() == 1


def test_retry_exhausted(monkeypatch):

    app = FastAPI()
    app.state.predictor = None

    loader = Mock(
        side_effect=ConnectionError("Server unavailable")
    )

    sleep = AsyncMock()

    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr("app.startup.asyncio.sleep", sleep)

    monkeypatch.setenv("MODEL_LOAD_MAX_ATTEMPTS", "5")
    monkeypatch.setenv("MODEL_LOAD_RETRY_DELAY", "5")

    asyncio.run(initialize_model(app))

    assert loader.call_count == 5
    assert sleep.await_count == 4
    assert app.state.predictor is None
    assert MODEL_LOADED._value.get() == 0


def test_invalid_model_is_not_retried(monkeypatch):

    app = FastAPI()
    app.state.predictor = None

    loader = Mock(
        side_effect=ValueError("Invalid model")
    )

    sleep = AsyncMock()

    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr("app.startup.asyncio.sleep", sleep)

    asyncio.run(initialize_model(app))

    assert loader.call_count == 1
    assert sleep.await_count == 0
    assert app.state.predictor is None
    assert MODEL_LOADED._value.get() == 0