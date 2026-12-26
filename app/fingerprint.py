
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.model_loader import EXPECTED_FEATURES


EXPECTED_FINGERPRINT = (
    "193686abac12bcd915544cb8c538fbee8d"
    "be08bf8ab036860768317a4e421e83"
)

EXPECTED_COUNT = 200
DECIMALS = 9


def load_reference_payloads(path: str | Path) -> pd.DataFrame:
    with Path(path).open(encoding="utf-8") as file:
        rows = [
            json.loads(line)["features"]
            for line in file
            if line.strip()
        ]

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


def verify_fingerprint(model, payload_path: str | Path) -> str:
    frame = load_reference_payloads(payload_path)

    observed = calculate_fingerprint(model, frame)

    if observed != EXPECTED_FINGERPRINT:
        raise ValueError("Model fingerprint mismatch")

    return observed
