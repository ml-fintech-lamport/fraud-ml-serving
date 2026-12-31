
from unittest.mock import Mock
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.model_loader import load_model, EXPECTED_FEATURES


@pytest.fixture
def settings():
    return Settings(
        model_uri="models:/FinTech-Fraud-Xgboost-Candidate/1",
        model_version="1",
        prediction_threshold=0.5,
        inference_threads=1,
        environment="production",
    )


@pytest.fixture
def fake_model(monkeypatch):
    metadata = SimpleNamespace(
        name="FinTech-Fraud-Xgboost-Candidate", version="1",
        tags={"approved_for_production": "yes"},
    )
    registry = Mock()
    registry.get_model_version.return_value = metadata
    monkeypatch.setattr("app.model_loader.MlflowClient", Mock(return_value=registry))
    model = Mock()

    model.feature_names_in_ = EXPECTED_FEATURES
    model.classes_ = [0, 1]

    members = []

    for _ in range(3):
        member = Mock()
        member.estimator.get_params.return_value = {
            "n_jobs": -1
        }
        members.append(member)

    model.calibrated_classifiers_ = members

    monkeypatch.setattr(
        "app.model_loader.load_verified_skops",
        Mock(return_value=model),
    )

    return model


def test_valid_model(settings, fake_model):
    model = load_model(settings)

    assert model is fake_model


def test_model_uri(settings, fake_model):
    from app.model_loader import load_verified_skops

    load_model(settings)

    load_verified_skops.assert_called_once_with(
        settings.model_uri
    )


def test_invalid_feature_schema(settings, fake_model):
    fake_model.feature_names_in_ = ["V1", "V2"]

    with pytest.raises(ValueError, match="feature schema"):
        load_model(settings)


def test_invalid_classes(settings, fake_model):
    fake_model.classes_ = [1, 2]

    with pytest.raises(ValueError, match="model classes"):
        load_model(settings)


def test_invalid_calibrated_members(settings, fake_model):
    fake_model.calibrated_classifiers_ = []

    with pytest.raises(ValueError, match="three calibrated members"):
        load_model(settings)


def test_missing_predict_proba(settings, fake_model):
    fake_model.predict_proba = None

    with pytest.raises(ValueError, match="predict_proba"):
        load_model(settings)


def test_inference_threads(settings, fake_model):
    load_model(settings)

    for member in fake_model.calibrated_classifiers_:
        member.estimator.set_params.assert_called_once_with(
            n_jobs=1
        )


@pytest.mark.parametrize("approval", [None, "no", "true", "YES", ""])
def test_production_rejects_unapproved_before_loading(
    monkeypatch, settings, fake_model, approval,
):
    from app.model_loader import MlflowClient, load_verified_skops
    metadata = MlflowClient.return_value.get_model_version.return_value
    metadata.tags = {} if approval is None else {"approved_for_production": approval}
    with pytest.raises(ValueError, match="not approved for production"):
        load_model(settings)
    load_verified_skops.assert_not_called()


def test_approval_reads_the_exact_pinned_version(settings, fake_model):
    from app.model_loader import MlflowClient
    load_model(settings)
    MlflowClient.return_value.get_model_version.assert_called_once_with(
        "FinTech-Fraud-Xgboost-Candidate", "1",
    )


def test_production_rejects_wrong_metadata_version(settings, fake_model):
    from app.model_loader import MlflowClient, load_verified_skops
    MlflowClient.return_value.get_model_version.return_value.version = "2"
    with pytest.raises(ValueError, match="not approved for production"):
        load_model(settings)
    load_verified_skops.assert_not_called()


def test_integration_allows_candidate_without_production_approval(settings, fake_model):
    from app.model_loader import MlflowClient
    MlflowClient.return_value.get_model_version.return_value.tags = {
        "approved_for_production": "no",
    }
    assert load_model(replace(settings, environment="integration")) is fake_model
    MlflowClient.assert_not_called()


def test_temporary_approval_lookup_failure_prevents_loading(settings, fake_model):
    from app.model_loader import MlflowClient, load_verified_skops
    MlflowClient.return_value.get_model_version.side_effect = ConnectionError("offline")
    with pytest.raises(ConnectionError):
        load_model(settings)
    load_verified_skops.assert_not_called()


@pytest.mark.parametrize("uri", ["./models", "models:/candidate/latest", "models:/candidate/0"])
def test_production_rejects_nonversioned_uri_before_registry_access(settings, fake_model, uri):
    from app.model_loader import MlflowClient, load_verified_skops
    with pytest.raises(ValueError, match="versioned MLflow model URI"):
        load_model(replace(settings, model_uri=uri))
    MlflowClient.assert_not_called()
    load_verified_skops.assert_not_called()
