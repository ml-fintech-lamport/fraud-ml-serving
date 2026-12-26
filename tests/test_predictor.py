
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.model_loader import EXPECTED_FEATURES
from app.predictor import Predictor


class FakeMember:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, frame):
        return np.array([
            [1 - self.probability, self.probability]
        ])


class FakeModel(FakeMember):
    def __init__(self):
        super().__init__(0.6)

        self.calibrated_classifiers_ = [
            FakeMember(0.4),
            FakeMember(0.6),
            FakeMember(0.8),
        ]

        self.last_frame = None

    def predict_proba(self, frame):
        self.last_frame = frame
        return super().predict_proba(frame)


@pytest.fixture
def features():
    return {
        name: float(i)
        for i, name in enumerate(EXPECTED_FEATURES)
    }


@pytest.fixture
def predictor():
    settings = Settings(
        model_uri="./models",
        model_version="1",
        prediction_threshold=0.5,
        inference_threads=1,
        environment="development",
    )

    return Predictor(FakeModel(), settings)


def test_prediction_probability(predictor, features):
    result = predictor.predict(features)

    assert result.probability == pytest.approx(0.6)


def test_prediction_class(predictor, features):
    result = predictor.predict(features)

    assert result.prediction == 1


def test_uncertainty_calculation(predictor, features):
    result = predictor.predict(features)

    expected = 2 * np.std([0.4, 0.6, 0.8], ddof=0)

    assert result.uncertainty == pytest.approx(expected)


def test_custom_threshold(predictor, features):
    predictor.threshold = 0.7

    result = predictor.predict(features)

    assert result.prediction == 0


def test_feature_order(predictor, features):
    reversed_features = dict(
        reversed(list(features.items()))
    )

    predictor.predict(reversed_features)

    frame = predictor.model.last_frame

    assert tuple(frame.columns) == EXPECTED_FEATURES
    assert frame.iloc[0].tolist() == list(features.values())


def test_missing_feature(predictor, features):
    features.pop("V1")

    with pytest.raises(ValueError, match="Invalid feature schema"):
        predictor.predict(features)


def test_extra_feature(predictor, features):
    features["Class"] = 1.0

    with pytest.raises(ValueError, match="Invalid feature schema"):
        predictor.predict(features)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_features(predictor, features, value):
    features["V1"] = value

    with pytest.raises(ValueError, match="Features must be finite"):
        predictor.predict(features)
