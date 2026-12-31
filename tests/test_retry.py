import asyncio
from unittest.mock import Mock, AsyncMock

import pytest
import requests
from fastapi import FastAPI
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import ErrorCode

from app.startup import initialize_model, is_retryable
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


def test_retries_continue_past_legacy_limit_with_capped_backoff(monkeypatch):

    app = FastAPI()
    app.state.predictor = None

    model = Mock()
    predictor = Mock()
    loader = Mock(side_effect=[ConnectionError("offline")] * 8 + [model])

    sleep = AsyncMock()

    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr("app.startup.asyncio.sleep", sleep)
    monkeypatch.setattr("app.startup.Predictor", Mock(return_value=predictor))

    monkeypatch.setenv("MODEL_LOAD_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("MODEL_LOAD_RETRY_DELAY", "5")

    asyncio.run(initialize_model(app))

    assert loader.call_count == 9
    assert [call.args[0] for call in sleep.await_args_list] == [5, 10, 20, 40, 60, 60, 60, 60]
    assert app.state.predictor is predictor
    assert MODEL_LOADED._value.get() == 1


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


def test_cancellation_during_backoff_is_propagated(monkeypatch):
    app = FastAPI()
    loader = Mock(side_effect=ConnectionError("offline"))
    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr("app.startup.asyncio.sleep", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(initialize_model(app))
    assert loader.call_count == 1
    assert app.state.predictor is None
    assert app.state.settings is None
    assert not app.state.initialization_failed
    assert MODEL_LOADED._value.get() == 0


def test_cancellation_during_loading_is_propagated(monkeypatch):
    app = FastAPI()
    monkeypatch.setattr("app.startup.load_model", Mock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(initialize_model(app))
    assert app.state.predictor is None
    assert MODEL_LOADED._value.get() == 0


def test_invalid_configuration_is_fatal_without_loading_or_retry(monkeypatch):
    app = FastAPI()
    loader = Mock()
    sleep = AsyncMock()
    monkeypatch.setenv("APP_ENV", "invalid")
    monkeypatch.setattr("app.startup.load_model", loader)
    monkeypatch.setattr("app.startup.asyncio.sleep", sleep)
    asyncio.run(initialize_model(app))
    loader.assert_not_called()
    sleep.assert_not_awaited()
    assert app.state.initialization_failed


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500, 502, 503, 504])
def test_http_retry_classification(status):
    response = requests.Response()
    response.status_code = status
    assert is_retryable(requests.HTTPError(response=response)) == (status >= 429)


@pytest.mark.parametrize("code", ["TEMPORARILY_UNAVAILABLE", "DEADLINE_EXCEEDED", "REQUEST_LIMIT_EXCEEDED", "INTERNAL_ERROR"])
def test_temporary_mlflow_errors_are_retryable(code):
    assert is_retryable(MlflowException("offline", error_code=ErrorCode.Value(code)))


@pytest.mark.parametrize("error", [requests.exceptions.SSLError("certificate"), ValueError("config"), MlflowException("denied", error_code=ErrorCode.Value("PERMISSION_DENIED"))])
def test_permanent_errors_are_not_retryable(error):
    assert not is_retryable(error)


@pytest.mark.parametrize("cause", [
    requests.exceptions.SSLError("certificate"),
    ValueError("invalid configuration"),
    MlflowException("denied", error_code=ErrorCode.Value("PERMISSION_DENIED")),
])
def test_wrapped_permanent_failure_is_not_retried(cause):
    error = MlflowException("generic internal error")
    error.__cause__ = cause
    assert not is_retryable(error)
