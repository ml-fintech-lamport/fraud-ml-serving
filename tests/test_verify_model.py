import sys
from unittest.mock import Mock

import pytest

from scripts import verify_model


def test_cli_rejects_removed_payloads_argument(monkeypatch):
    load_model = Mock()
    monkeypatch.setattr(verify_model, "load_model", load_model)
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", "reference.jsonl")
    monkeypatch.setattr(sys, "argv", ["verify_model", "--payloads", "anything.jsonl"])
    assert verify_model.main() == 1
    load_model.assert_called_once()


def test_cli_rejects_file_outside_configured_root(monkeypatch, tmp_path):
    approved = tmp_path / "reference"
    approved.mkdir()
    outside = tmp_path / "outside.jsonl"
    outside.write_text("outside reference", encoding="utf-8")
    monkeypatch.setenv("MODEL_URI", "models:/candidate/1")
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", str(outside))
    monkeypatch.setenv("FINGERPRINT_REFERENCE_ROOT", str(approved))
    monkeypatch.setattr(verify_model, "load_model", Mock())
    monkeypatch.setattr(sys, "argv", ["verify_model"])
    read_file = Mock(side_effect=AssertionError("outside file must not reach open"))
    monkeypatch.setattr("app.file_security.os.open", read_file)
    assert verify_model.main() == 1
    read_file.assert_not_called()


def test_cli_uses_operator_configured_reference_path(monkeypatch, tmp_path):
    payload = tmp_path / "reference.jsonl"
    monkeypatch.setenv("MODEL_URI", "./models")
    monkeypatch.setenv("FINGERPRINT_PAYLOAD_PATH", str(payload))
    model = Mock()
    monkeypatch.setattr(verify_model, "load_model", Mock(return_value=model))
    verifier = Mock(return_value="fingerprint")
    monkeypatch.setattr(verify_model, "verify_fingerprint", verifier)
    monkeypatch.setattr(sys, "argv", ["verify_model"])

    assert verify_model.main() == 0
    verifier.assert_called_once_with(model, str(payload))


def test_cli_rejects_missing_reference_configuration(monkeypatch):
    loader = Mock()
    monkeypatch.setenv("MODEL_URI", "./models")
    monkeypatch.delenv("FINGERPRINT_PAYLOAD_PATH", raising=False)
    monkeypatch.setattr(verify_model, "load_model", loader)
    monkeypatch.setattr(sys, "argv", ["verify_model"])

    assert verify_model.main() == 1
    loader.assert_not_called()
