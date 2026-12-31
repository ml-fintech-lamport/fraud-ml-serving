"""Validate the approved Skops artifact before any model deserialization."""

from pathlib import Path
from pathlib import PurePosixPath
from io import BytesIO
import re
from zipfile import ZipFile, BadZipFile

import mlflow.artifacts
from mlflow.environment_variables import (
    MLFLOW_ALLOW_MODEL_CODE_EXECUTION,
    MLFLOW_ALLOW_PICKLE_DESERIALIZATION,
)
import skops.io
import yaml

from app.file_security import read_regular_file


# Reviewed types required by the existing calibrated XGBoost candidate.
# Never extend this list from artifact metadata or get_untrusted_types().
TRUSTED_MODEL_TYPES = frozenset({
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
    "sklearn.model_selection._split.StratifiedKFold",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
})


def load_verified_skops(model_uri: str):
    # Preserve MLflow's existing global deserialization kill switches.
    if not MLFLOW_ALLOW_MODEL_CODE_EXECUTION.get() or not MLFLOW_ALLOW_PICKLE_DESERIALIZATION.get():
        raise ValueError("Model deserialization is disabled by deployment policy")
    if model_uri.startswith("models:/"):
        if re.fullmatch(r"models:/[^/@]+/[1-9][0-9]*", model_uri) is None:
            raise ValueError("Only pinned registry URIs are allowed")
        root = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri)).absolute()
    else:
        # Development supports local directories; no other remote URI schemes.
        if ":/" in model_uri and not Path(model_uri).is_absolute():
            raise ValueError("Only pinned registry URIs or local model directories are allowed")
        root = Path(model_uri).absolute()

    metadata = yaml.safe_load(read_regular_file(
        root / "MLmodel", allowed_root=root, max_bytes=1024 * 1024,
    ))
    if not isinstance(metadata, dict) or not isinstance(metadata.get("flavors"), dict):
        raise ValueError("Invalid model metadata")
    flavors = metadata["flavors"]
    sklearn = flavors.get("sklearn", {})
    python = flavors.get("python_function", {})
    if not isinstance(sklearn, dict) or not isinstance(python, dict):
        raise ValueError("Invalid model flavors")
    if sklearn.get("serialization_format") != "skops":
        raise ValueError("Only Skops serialization is approved")
    if sklearn.get("pickled_model") != "model.skops":
        raise ValueError("Invalid Skops artifact path")
    if sklearn.get("code") or python.get("code") or metadata.get("code_paths"):
        raise ValueError("Artifact-supplied Python code is not allowed")
    if python.get("loader_module", "mlflow.sklearn") != "mlflow.sklearn":
        raise ValueError("Custom model loaders are not allowed")
    declared_types = sklearn.get("skops_trusted_types", [])
    if not isinstance(declared_types, list) or any(
        not isinstance(name, str) or name not in TRUSTED_MODEL_TYPES
        for name in declared_types
    ):
        raise ValueError("Model declares unapproved trusted types")

    data = read_regular_file(root / "model.skops", allowed_root=root, max_bytes=32 * 1024 * 1024)
    try:
        with ZipFile(BytesIO(data)) as archive:
            members = archive.infolist()
            if len(members) > 10000 or sum(item.file_size for item in members) > 256 * 1024 * 1024:
                raise ValueError("Skops archive exceeds the allowed size")
            names = [item.orig_filename for item in members]
            if any(item.flag_bits & 1 for item in members) or any(
                PurePosixPath(name).is_absolute()
                or ".." in PurePosixPath(name).parts
                or "\\" in name or "\x00" in name
                for name in names
            ) or len(set(names)) != len(names):
                raise ValueError("Unsafe Skops archive member")
    except BadZipFile:
        raise ValueError("Invalid Skops archive") from None
    # Inspect and load the same immutable bytes, avoiding a second path open.
    unknown = set(skops.io.get_untrusted_types(data=data)) - TRUSTED_MODEL_TYPES
    if unknown:
        raise ValueError("Skops artifact contains unapproved types")
    return skops.io.loads(data, trusted=sorted(TRUSTED_MODEL_TYPES))
