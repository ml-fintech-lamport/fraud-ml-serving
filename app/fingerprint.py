
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from app.model_loader import EXPECTED_FEATURES
from app.file_security import read_regular_file


EXPECTED_FINGERPRINT = (
    "193686abac12bcd915544cb8c538fbee8d"
    "be08bf8ab036860768317a4e421e83"
)

EXPECTED_COUNT = 200
DECIMALS = 9


def load_reference_payloads(
    path: str | Path, *, allowed_root: str | Path | None = None,
) -> pd.DataFrame:
    candidate = Path(path)
    if candidate.suffix.lower() != ".jsonl" or ":" in candidate.name:
        raise ValueError("Expected a JSONL reference file without alternate data streams")
    configured_root = allowed_root or os.getenv("FINGERPRINT_REFERENCE_ROOT")
    root = Path(configured_root) if configured_root else (
        Path("/reference") if os.name == "posix" else Path.cwd() / "reference"
    )
    # Preserve the existing exact read-only mount without authorizing other
    # files under /. An explicit root always takes precedence over this alias.
    if not configured_root and os.name == "posix" and str(path) == "/reference.jsonl":
        root = Path("/")
        path = Path("reference.jsonl")
    data = read_regular_file(path, allowed_root=root, max_bytes=2 * 1024 * 1024)
    rows = []
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(record.get("features"), dict):
                raise ValueError("Invalid reference transaction")
            rows.append(record["features"])
            if len(rows) > EXPECTED_COUNT:
                raise ValueError("Expected 200 reference transactions")

    if len(rows) != EXPECTED_COUNT:
        raise ValueError("Expected 200 reference transactions")

    for row in rows:
        if set(row) != set(EXPECTED_FEATURES):
            raise ValueError("Invalid reference feature schema")

    frame = pd.DataFrame(
        rows,
        columns=EXPECTED_FEATURES,
        dtype=float,
    )

    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Reference features must be finite")

    return frame


def calculate_fingerprint(model, frame: pd.DataFrame) -> str:
    probabilities = np.asarray(
        model.predict_proba(frame)[:, 1],
        dtype=np.float64,
    )

    if probabilities.shape != (EXPECTED_COUNT,):
        raise ValueError("Invalid probability count")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid model probabilities")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Probabilities outside valid range")

    rounded = np.round(probabilities, DECIMALS)

    return hashlib.sha256(rounded.tobytes()).hexdigest()


def verify_fingerprint(
    model, payload_path: str | Path, *, allowed_root: str | Path | None = None,
) -> str:
    frame = load_reference_payloads(payload_path, allowed_root=allowed_root)

    observed = calculate_fingerprint(model, frame)

    if observed != EXPECTED_FINGERPRINT:
        raise ValueError("Model fingerprint mismatch")

    return observed
