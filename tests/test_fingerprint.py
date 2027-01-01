
import hashlib
import json
from unittest.mock import Mock

import numpy as np
import pytest

from app.model_loader import EXPECTED_FEATURES
from app.fingerprint import (
    load_reference_payloads,
    calculate_fingerprint,
    verify_fingerprint,
)


@pytest.fixture
def reference_file(tmp_path, monkeypatch):
    monkeypatch.setenv("FINGERPRINT_REFERENCE_ROOT", str(tmp_path))
    path = tmp_path / "transactions.jsonl"

    rows = [
        {
            "transaction_id": f"TX-{i}",
            "features": {
                name: 0.5 for name in EXPECTED_FEATURES
            },
        }
        for i in range(200)
    ]

    path.write_text(
        "\n".join(json.dumps(row) for row in rows),
        encoding="utf-8",
    )

    return path


@pytest.fixture
def model():
    model = Mock()

    model.predict_proba.return_value = np.tile(
        [0.8, 0.2], (200, 1)
    )

    return model


def test_load_reference_payloads(reference_file):
    frame = load_reference_payloads(reference_file)

    assert frame.shape == (200, 29)
    assert tuple(frame.columns) == EXPECTED_FEATURES


def test_fingerprint_calculation(model, reference_file):
    frame = load_reference_payloads(reference_file)

    expected = hashlib.sha256(
        np.full(200, 0.2, dtype=np.float64).tobytes()
    ).hexdigest()

    assert calculate_fingerprint(model, frame) == expected


def test_fingerprint_match(
    monkeypatch, model, reference_file
):
    frame = load_reference_payloads(reference_file)
    expected = calculate_fingerprint(model, frame)

    monkeypatch.setattr(
        "app.fingerprint.EXPECTED_FINGERPRINT",
        expected,
    )

    assert verify_fingerprint(
        model, reference_file
    ) == expected


def test_fingerprint_mismatch(model, reference_file):
    with pytest.raises(
        ValueError, match="Model fingerprint mismatch"
    ):
        verify_fingerprint(model, reference_file)


def test_invalid_transaction_count(reference_file):
    lines = reference_file.read_text(
        encoding="utf-8"
    ).splitlines()

    reference_file.write_text(
        "\n".join(lines[:-1]),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match="Expected 200"
    ):
        load_reference_payloads(reference_file)


def test_invalid_feature_schema(reference_file):
    lines = reference_file.read_text(
        encoding="utf-8"
    ).splitlines()

    row = json.loads(lines[0])
    row["features"].pop("V1")
    lines[0] = json.dumps(row)

    reference_file.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match="Invalid reference feature schema"
    ):
        load_reference_payloads(reference_file)


@pytest.mark.parametrize(
    "probability",
    [float("nan"), float("inf"), -0.1, 1.1],
)
def test_invalid_probabilities(
    model, reference_file, probability
):
    model.predict_proba.return_value = np.tile(
        [0.0, probability], (200, 1)
    )

    frame = load_reference_payloads(reference_file)

    with pytest.raises(ValueError):
        calculate_fingerprint(model, frame)


def test_invalid_probability_count(model, reference_file):
    model.predict_proba.return_value = np.tile(
        [0.8, 0.2], (199, 1)
    )

    frame = load_reference_payloads(reference_file)

    with pytest.raises(
        ValueError, match="Invalid probability count"
    ):
        calculate_fingerprint(model, frame)


def test_reference_path_outside_explicit_root_is_rejected(reference_file, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        load_reference_payloads(reference_file, allowed_root=tmp_path / "approved")


def test_reference_parent_traversal_is_rejected(reference_file):
    with pytest.raises(ValueError, match="approved directory"):
        load_reference_payloads(reference_file.parent / ".." / reference_file.name)


def test_more_than_200_reference_transactions_is_rejected(reference_file):
    line = reference_file.read_text(encoding="utf-8").splitlines()[0]
    reference_file.write_text("\n".join([line] * 201), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 200"):
        load_reference_payloads(reference_file)


@pytest.mark.parametrize("name", ["secret.env", "reference.jsonl:hidden.jsonl"])
def test_rejects_other_file_types_and_alternate_streams(tmp_path, name):
    with pytest.raises(ValueError, match="JSONL reference"):
        load_reference_payloads(tmp_path / name, allowed_root=tmp_path)
