import os
import re
import math

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model_uri: str
    model_version: str
    prediction_threshold: float
    inference_threads: int
    environment: str
    model_load_max_attempts: int = 5
    model_load_retry_delay: float = 5.0
    fingerprint_payload_path: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":

        settings = cls(
            model_uri=os.getenv(
                "MODEL_URI",
                "models:/FinTech-Fraud-Xgboost-Candidate/1",
            ),
            model_version=os.getenv("MODEL_VERSION", "1"),
            prediction_threshold=float(
                os.getenv("PREDICTION_THRESHOLD", "0.5")
            ),
            inference_threads=int(
                os.getenv("INFERENCE_THREADS", "1")
            ),
            environment=os.getenv(
                "APP_ENV", "development"
            ),
            model_load_max_attempts=int(
                os.getenv("MODEL_LOAD_MAX_ATTEMPTS", "5")
            ),
            model_load_retry_delay=float(
                os.getenv("MODEL_LOAD_RETRY_DELAY", "5")
            ),
            fingerprint_payload_path=os.getenv(
                "FINGERPRINT_PAYLOAD_PATH"
            ),
        )

        if not settings.model_uri.strip():
            raise ValueError("MODEL_URI cannot be empty")

        if not re.fullmatch(r"[1-9][0-9]*", settings.model_version):
            raise ValueError("MODEL_VERSION must be a positive integer")

        if settings.environment not in (
            "development",
            "production",
        ):
            raise ValueError("Invalid APP_ENV")

        if not 0 <= settings.prediction_threshold <= 1:
            raise ValueError(
                "PREDICTION_THRESHOLD must be between 0 and 1"
            )

        if settings.inference_threads < 1:
            raise ValueError(
                "INFERENCE_THREADS must be at least 1"
            )

        if not 1 <= settings.model_load_max_attempts <= 10:
            raise ValueError(
                "MODEL_LOAD_MAX_ATTEMPTS must be between 1 and 10"
            )

        if (
            not math.isfinite(settings.model_load_retry_delay)
            or not 0 < settings.model_load_retry_delay <= 60
        ):
            raise ValueError(
                "MODEL_LOAD_RETRY_DELAY must be between 0 and 60 seconds"
            )

        if settings.model_uri.startswith("models:"):
            match = re.fullmatch(
                r"models:/[^/@]+/([1-9][0-9]*)",
                settings.model_uri,
            )

            if match is None:
                raise ValueError(
                    "MODEL_URI must use a pinned model version"
                )

            if match.group(1) != settings.model_version:
                raise ValueError(
                    "MODEL_URI and MODEL_VERSION do not match"
                )

        elif settings.environment == "production":
            raise ValueError(
                "Production requires a versioned MLflow model URI"
            )

        if settings.fingerprint_payload_path is not None:
            if not settings.fingerprint_payload_path.strip():
                raise ValueError(
                    "FINGERPRINT_PAYLOAD_PATH cannot be empty"
                )

        if settings.environment == "production":
            if not settings.fingerprint_payload_path:
                raise ValueError(
                    "Production requires FINGERPRINT_PAYLOAD_PATH"
                )

        return settings