import pytest


@pytest.fixture(autouse=True)
def isolated_serving_environment(monkeypatch):
    """Keep unit tests independent of the developer's serving configuration."""
    for name in (
        "APP_ENV", "MODEL_URI", "MODEL_VERSION", "PREDICTION_THRESHOLD",
        "INFERENCE_THREADS", "MODEL_LOAD_MAX_ATTEMPTS",
        "MODEL_LOAD_RETRY_DELAY", "FINGERPRINT_PAYLOAD_PATH",
        "FINGERPRINT_REFERENCE_ROOT",
        "MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "MLFLOW_ALLOW_PICKLE_DESERIALIZATION",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("MODEL_URI", "./models")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:1")
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "http://127.0.0.1:1")
