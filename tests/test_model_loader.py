
from unittest.mock import Mock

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
        "app.model_loader.mlflow.sklearn.load_model",
        Mock(return_value=model),
    )

    return model


def test_valid_model(settings, fake_model):
    model = load_model(settings)

    assert model is fake_model


def test_model_uri(settings, fake_model):
    from app.model_loader import mlflow

    load_model(settings)

    mlflow.sklearn.load_model.assert_called_once_with(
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
