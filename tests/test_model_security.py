from unittest.mock import Mock
from io import BytesIO
from zipfile import ZipFile, ZipInfo

import pytest
import yaml

from app.model_security import load_verified_skops, TRUSTED_MODEL_TYPES


@pytest.fixture
def artifact(tmp_path, monkeypatch):
    metadata = {"flavors": {"sklearn": {
        "serialization_format": "skops",
        "pickled_model": "model.skops",
        "skops_trusted_types": sorted(TRUSTED_MODEL_TYPES),
    }, "python_function": {"loader_module": "mlflow.sklearn"}}}
    (tmp_path / "MLmodel").write_text(yaml.safe_dump(metadata), encoding="utf-8")
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("schema.json", "{}")
    (tmp_path / "model.skops").write_bytes(buffer.getvalue())
    monkeypatch.setattr("app.model_security.skops.io.get_untrusted_types", Mock(return_value=sorted(TRUSTED_MODEL_TYPES)))
    monkeypatch.setattr("app.model_security.skops.io.loads", Mock(return_value=object()))
    return tmp_path, metadata


def test_only_reviewed_types_and_validated_bytes_are_loaded(artifact):
    from app.model_security import skops
    root, _ = artifact
    data = (root / "model.skops").read_bytes()
    load_verified_skops(str(root))
    skops.io.get_untrusted_types.assert_called_once_with(data=data)
    skops.io.loads.assert_called_once_with(data, trusted=sorted(TRUSTED_MODEL_TYPES))


@pytest.mark.parametrize("field,value", [
    ("serialization_format", "pickle"),
    ("serialization_format", "cloudpickle"),
    ("serialization_format", None),
    ("pickled_model", "../model.skops"),
    ("pickled_model", "/model.skops"),
    ("code", "artifact_code"),
    ("skops_trusted_types", ["os.system"]),
    ("skops_trusted_types", "xgboost.core.Booster"),
])
def test_rejects_unsafe_metadata_before_deserialization(artifact, field, value):
    from app.model_security import skops
    root, metadata = artifact
    metadata["flavors"]["sklearn"][field] = value
    (root / "MLmodel").write_text(yaml.safe_dump(metadata), encoding="utf-8")
    with pytest.raises(ValueError):
        load_verified_skops(str(root))
    skops.io.loads.assert_not_called()


def test_rejects_embedded_types_absent_from_service_allowlist(artifact):
    from app.model_security import skops
    root, _ = artifact
    skops.io.get_untrusted_types.return_value = ["subprocess.Popen"]
    with pytest.raises(ValueError, match="unapproved types"):
        load_verified_skops(str(root))
    skops.io.loads.assert_not_called()


def test_rejects_custom_python_loader(artifact):
    from app.model_security import skops
    root, metadata = artifact
    metadata["flavors"]["python_function"]["loader_module"] = "untrusted.loader"
    (root / "MLmodel").write_text(yaml.safe_dump(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Custom model loaders"):
        load_verified_skops(str(root))
    skops.io.loads.assert_not_called()


def test_registry_download_uses_the_pinned_uri(artifact, monkeypatch):
    root, _ = artifact
    download = Mock(return_value=str(root))
    monkeypatch.setattr("app.model_security.mlflow.artifacts.download_artifacts", download)
    uri = "models:/FinTech-Fraud-Xgboost-Candidate/1"
    load_verified_skops(uri)
    download.assert_called_once_with(artifact_uri=uri)


@pytest.mark.parametrize("uri", ["https://untrusted/model", "s3://untrusted/model", "runs:/mutable/model"])
def test_development_does_not_add_other_remote_provenance_sources(uri):
    with pytest.raises(ValueError, match="Only pinned registry"):
        load_verified_skops(uri)


@pytest.mark.parametrize("name", ["../payload", "/payload", "folder\\payload"])
def test_rejects_unsafe_archive_members(artifact, name):
    from app.model_security import skops
    root, _ = artifact
    with ZipFile(root / "model.skops", "w") as archive:
        # Preserve the raw name: ZipInfo otherwise normalizes Windows slashes.
        info = ZipInfo()
        info.filename = name
        archive.writestr(info, "bad")
    with pytest.raises(ValueError, match="Unsafe Skops archive"):
        load_verified_skops(str(root))
    skops.io.loads.assert_not_called()


def test_rejects_invalid_archive_before_type_inspection(artifact):
    from app.model_security import skops
    root, _ = artifact
    (root / "model.skops").write_bytes(b"not a zip archive")
    with pytest.raises(ValueError, match="Invalid Skops archive"):
        load_verified_skops(str(root))
    skops.io.get_untrusted_types.assert_not_called()
    skops.io.loads.assert_not_called()


def test_rejects_mutable_registry_reference_before_download(monkeypatch):
    download = Mock()
    monkeypatch.setattr("app.model_security.mlflow.artifacts.download_artifacts", download)
    with pytest.raises(ValueError, match="pinned registry"):
        load_verified_skops("models:/candidate/latest")
    download.assert_not_called()


@pytest.mark.parametrize("flag", ["MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "MLFLOW_ALLOW_PICKLE_DESERIALIZATION"])
def test_preserves_deployment_deserialization_kill_switches(artifact, monkeypatch, flag):
    from app.model_security import skops
    root, _ = artifact
    monkeypatch.setenv(flag, "false")
    with pytest.raises(ValueError, match="disabled by deployment policy"):
        load_verified_skops(str(root))
    skops.io.get_untrusted_types.assert_not_called()
    skops.io.loads.assert_not_called()
