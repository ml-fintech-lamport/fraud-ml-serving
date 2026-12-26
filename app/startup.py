import asyncio
import logging

import requests

from fastapi import FastAPI
from mlflow.exceptions import MlflowException

from app.config import Settings
from app.model_loader import load_model
from app.predictor import Predictor
from app.metrics import MODEL_LOADED
from app.fingerprint import verify_fingerprint


logger = logging.getLogger(__name__)


def is_retryable(exc: Exception) -> bool:

    if isinstance(exc, requests.exceptions.SSLError):
        return False

    if isinstance(exc, (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        ConnectionError,
        TimeoutError,
    )):
        return True

    if isinstance(exc, requests.exceptions.HTTPError):
        return (
            exc.response is not None
            and exc.response.status_code in (
                429, 500, 502, 503, 504
            )
        )

    if isinstance(exc, MlflowException):
        return exc.error_code in (
            "TEMPORARILY_UNAVAILABLE",
            "DEADLINE_EXCEEDED",
            "REQUEST_LIMIT_EXCEEDED",
            "INTERNAL_ERROR",
        )

    return False


async def initialize_model(app: FastAPI):

    MODEL_LOADED.set(0)

    app.state.predictor = None
    app.state.settings = None

    try:
        settings = Settings.from_env()

        delay = settings.model_load_retry_delay
        max_attempts = settings.model_load_max_attempts

        for attempt in range(1, max_attempts + 1):

            logger.info(
                "Model loading attempt %s/%s",
                attempt,
                max_attempts,
            )

            try:
                model = await asyncio.to_thread(
                    load_model,
                    settings,
                )

            except asyncio.CancelledError:
                raise

            except Exception as exc:

                if (
                    attempt >= max_attempts
                    or not is_retryable(exc)
                ):
                    raise

                logger.warning(
                    "Temporary model loading failure: %s. "
                    "Retrying in %.1f seconds",
                    type(exc).__name__,
                    delay,
                )

                await asyncio.sleep(delay)

                delay = min(delay * 2, 60.0)

                continue

            if settings.fingerprint_payload_path:

                logger.info(
                    "Verifying model fingerprint"
                )

                await asyncio.to_thread(
                    verify_fingerprint,
                    model,
                    settings.fingerprint_payload_path,
                )

                logger.info(
                    "Model fingerprint verified: MATCH"
                )

            else:
                logger.warning(
                    "Fingerprint verification skipped "
                    "in development mode"
                )

            predictor = Predictor(model, settings)

            app.state.settings = settings
            app.state.predictor = predictor

            MODEL_LOADED.set(1)

            logger.info("Inference service ready")

            return

    except asyncio.CancelledError:
        raise

    except Exception as exc:

        app.state.predictor = None
        app.state.settings = None

        MODEL_LOADED.set(0)

        logger.error(
            "Model initialization failed: %s",
            type(exc).__name__,
        )