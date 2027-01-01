import sys
from unittest.mock import Mock

import pytest

from scripts import verify_model


def test_cli_cannot_override_approved_root(monkeypatch, tmp_path):
    load_model = Mock()
    monkeypatch.setattr(verify_model, "load_model", load_model)
    monkeypatch.setattr(sys, "argv", [
        "verify_model", "--payloads", str(tmp_path / "outside.jsonl"),
        "--reference-root", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as exc:
        verify_model.main()
    assert exc.value.code == 2
    load_model.assert_not_called()


def test_cli_rejects_file_outside_configured_root(monkeypatch, tmp_path):
    approved = tmp_path / "reference"
    approved.mkdir()
    outside = tmp_path / "outside.jsonl"
    outside.write_text("outside reference", encoding="utf-8")
    monkeypatch.setenv("FINGERPRINT_REFERENCE_ROOT", str(approved))
    monkeypatch.setattr(verify_model, "load_model", Mock())
    monkeypatch.setattr(sys, "argv", ["verify_model", "--payloads", str(outside)])
    read_file = Mock(side_effect=AssertionError("outside file must not reach open"))
    monkeypatch.setattr("app.file_security.os.open", read_file)
    assert verify_model.main() == 1
    read_file.assert_not_called()
