
import pytest

from app.config import Settings


MODEL_URI = "models:/FinTech-Fraud-Xgboost-Candidate/1"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    variables = [
        "APP_ENV",
        "MODEL_URI",
        "MODEL_VERSION",
        "PREDICTION_THRESHOLD",
        "INFERENCE_THREADS",
        "FINGERPRINT_PAYLOAD_PATH",
        "MODEL_LOAD_RETRY_DELAY",
    ]

    for variable in variables:
        monkeypatch.delenv(variable, raising=False)


def test_default_settings(monkeypatch):
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "reference.jsonl")
    settings = Settings.from_env()

    assert settings.model_uri == MODEL_URI
    assert settings.model_version == "1"
    assert settings.environment == "development"
    assert settings.prediction_threshold == 0.5
    assert settings.inference_threads == 1


def test_local_model_allowed_in_development(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("MODEL_URI", "./models")

    settings = Settings.from_env()

    assert settings.model_uri == "./models"


def test_local_model_rejected_in_production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("MODEL_URI", "./models")

    with pytest.raises(ValueError, match="Production requires"):
        Settings.from_env()


def test_versioned_model_allowed_in_production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("MODEL_URI", MODEL_URI)
    monkeypatch.setenv("MODEL_VERSION", "1")
    monkeypatch.setenv(
        "FINGERPRINT_PAYLOAD_PATH",
        "/reference/transactions.jsonl",
    )

    settings = Settings.from_env()

    assert settings.environment == "production"
    assert settings.model_uri == MODEL_URI
    assert settings.model_version == "1"
    assert settings.fingerprint_payload_path == (
        "/reference/transactions.jsonl"
    )


def test_model_version_mismatch(monkeypatch):
    monkeypatch.setenv("MODEL_URI", MODEL_URI)
    monkeypatch.setenv("MODEL_VERSION", "2")

    with pytest.raises(ValueError, match="do not match"):
        Settings.from_env()


def test_model_alias_rejected(monkeypatch):
    monkeypatch.setenv(
        "MODEL_URI",
        "models:/FinTech-Fraud-Xgboost-Candidate@champion-candidate",
    )

    with pytest.raises(ValueError, match="pinned model version"):
        Settings.from_env()


@pytest.mark.parametrize("threshold", ["-0.1", "1.1", "nan"])
def test_invalid_threshold(monkeypatch, threshold):
    monkeypatch.setenv("PREDICTION_THRESHOLD", threshold)

    with pytest.raises(ValueError):
        Settings.from_env()


@pytest.mark.parametrize("threads", ["0", "-1"])
def test_invalid_inference_threads(monkeypatch, threads):
    monkeypatch.setenv("INFERENCE_THREADS", threads)

    with pytest.raises(ValueError):
        Settings.from_env()


def test_invalid_environment(monkeypatch):
    monkeypatch.setenv("APP_ENV", "unknown")

    with pytest.raises(ValueError, match="Invalid APP_ENV"):
        Settings.from_env()


def test_empty_model_uri(monkeypatch):
    monkeypatch.setenv("MODEL_URI", "")

    with pytest.raises(ValueError, match="MODEL_URI cannot be empty"):
        Settings.from_env()


@pytest.mark.parametrize("version", ["0", "-1", "latest"])
def test_invalid_model_version(monkeypatch, version):
    monkeypatch.setenv("MODEL_VERSION", version)

    with pytest.raises(ValueError):
        Settings.from_env()

def test_production_requires_fingerprint_path(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("MODEL_URI", MODEL_URI)
    monkeypatch.setenv("MODEL_VERSION", "1")
    monkeypatch.delenv(
        "FINGERPRINT_PAYLOAD_PATH",
        raising=False,
    )

    with pytest.raises(
        ValueError,
        match="Registry models require FINGERPRINT_PAYLOAD_PATH",
    ):
        Settings.from_env()


def test_empty_fingerprint_path_rejected(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("MODEL_URI", MODEL_URI)
    monkeypatch.setenv("MODEL_VERSION", "1")
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "   ")

    with pytest.raises(
        ValueError,
        match="FINGERPRINT_PAYLOAD_PATH cannot be empty",
    ):
        Settings.from_env()


def test_development_without_fingerprint(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("MODEL_URI", "./models")
    monkeypatch.setenv("MODEL_VERSION", "1")
    monkeypatch.delenv(
        "FINGERPRINT_PAYLOAD_PATH",
        raising=False,
    )

    settings = Settings.from_env()

    assert settings.fingerprint_payload_path is None


def test_development_with_fingerprint(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("MODEL_URI", MODEL_URI)
    monkeypatch.setenv("MODEL_VERSION", "1")
    monkeypatch.setenv(
        "FINGERPRINT_PAYLOAD_PATH",
        "/reference/transactions.jsonl",
    )

    settings = Settings.from_env()

    assert settings.fingerprint_payload_path == (
        "/reference/transactions.jsonl"
    )


@pytest.mark.parametrize("environment", ["development", "integration", "production"])
def test_registry_requires_fingerprint_in_every_environment(monkeypatch, environment):
    monkeypatch.setenv("APP_ENV", environment)
    monkeypatch.setenv("MODEL_URI", MODEL_URI)
    with pytest.raises(ValueError, match="Registry models require"):
        Settings.from_env()


def test_explicit_integration_mode(monkeypatch):
    monkeypatch.setenv("APP_ENV", "integration")
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "reference.jsonl")
    assert Settings.from_env().environment == "integration"


def test_integration_rejects_local_model(monkeypatch):
    monkeypatch.setenv("APP_ENV", "integration")
    monkeypatch.setenv("MODEL_URI", "./models")
    with pytest.raises(ValueError, match="versioned MLflow model URI"):
        Settings.from_env()


@pytest.mark.parametrize("delay", ["0", "-1", "61", "nan", "inf"])
def test_invalid_retry_delay(monkeypatch, delay):
    monkeypatch.setenv("MODEL_URI", "./models")
    monkeypatch.setenv("MODEL_LOAD_RETRY_DELAY", delay)
    with pytest.raises(ValueError, match="MODEL_LOAD_RETRY_DELAY"):
        Settings.from_env()
