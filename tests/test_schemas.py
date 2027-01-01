
import pytest
from pydantic import ValidationError

from app.schemas import PredictRequest, PredictResponse
from app.model_loader import EXPECTED_FEATURES


@pytest.fixture
def payload():
    return {
        "transaction_id": "TX-001",
        "features": {
            name: 0.5 for name in EXPECTED_FEATURES
        },
    }


def test_valid_request(payload):
    request = PredictRequest(**payload)

    assert request.transaction_id == "TX-001"
    assert len(request.features) == 29


@pytest.mark.parametrize(
    "transaction_id",
    ["", "TX 001", "X" * 101, 123],
)
def test_invalid_transaction_id(payload, transaction_id):
    payload["transaction_id"] = transaction_id

    with pytest.raises(ValidationError):
        PredictRequest(**payload)


def test_missing_feature(payload):
    payload["features"].pop("V1")

    with pytest.raises(ValidationError):
        PredictRequest(**payload)


@pytest.mark.parametrize("feature", ["Class", "Time"])
def test_extra_feature(payload, feature):
    payload["features"][feature] = 1.0

    with pytest.raises(ValidationError):
        PredictRequest(**payload)


@pytest.mark.parametrize(
    "value",
    [
        True,
        "0.5",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_feature_value(payload, value):
    payload["features"]["V1"] = value

    with pytest.raises(ValidationError):
        PredictRequest(**payload)


def test_extra_request_field(payload):
    payload["unexpected"] = "value"

    with pytest.raises(ValidationError):
        PredictRequest(**payload)


@pytest.fixture
def response_payload():
    return {
        "transaction_id": "TX-001",
        "prediction": 1,
        "probability": 0.8,
        "uncertainty": 0.2,
        "model_version": "1",
        "inference_ms": 75,
    }


def test_valid_response(response_payload):
    response = PredictResponse(**response_payload)

    assert response.prediction == 1
    assert response.model_version == "1"


@pytest.mark.parametrize(
    "field,value",
    [
        ("prediction", 2),
        ("probability", -0.1),
        ("probability", 1.1),
        ("uncertainty", -0.1),
        ("uncertainty", 1.1),
        ("model_version", ""),
        ("inference_ms", -1),
    ],
)
def test_invalid_response(response_payload, field, value):
    response_payload[field] = value

    with pytest.raises(ValidationError):
        PredictResponse(**response_payload)
