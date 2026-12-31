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


def _is_retryable_exception(exc: Exception) -> bool:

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


def is_retryable(exc: Exception) -> bool:
    if not _is_retryable_exception(exc):
        return False

    # MLflow may wrap a permanent TLS/auth/configuration failure in a generic
    # INTERNAL_ERROR. Do not turn such a failure into an infinite retry loop.
    seen = {id(exc)}
    cause = exc.__cause__ or exc.__context__
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, (
            requests.exceptions.SSLError,
            requests.exceptions.HTTPError,
            MlflowException,
            ValueError,
            FileNotFoundError,
        )) and not _is_retryable_exception(cause):
            return False
        cause = cause.__cause__ or cause.__context__
    return True


async def initialize_model(app: FastAPI):

    MODEL_LOADED.set(0)

    app.state.predictor = None
    app.state.settings = None
    app.state.initialization_failed = False
    settings = None

    try:
        settings = Settings.from_env()

        delay = settings.model_load_retry_delay
        attempt = 0
        while True:
            attempt += 1

            logger.info(
                "Model loading attempt %s",
                attempt,
            )

            try:
                model = await asyncio.to_thread(
                    load_model,
                    settings,
                )

            except asyncio.CancelledError:
                raise

            except Exception as exc:

                if not is_retryable(exc):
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
        app.state.predictor = None
        app.state.settings = None
        MODEL_LOADED.set(0)
        raise

    except Exception as exc:

        app.state.predictor = None
        app.state.settings = None

        MODEL_LOADED.set(0)

        # Latch terminal registry/integrity failures until an operator restarts
        # the process. Never trigger a self-restart loop. Missing local models
        # remain a supported offline-development state (including CI).
        app.state.initialization_failed = (
            settings is None
            or settings.environment != "development"
            or settings.model_uri.startswith("models:")
            or settings.fingerprint_payload_path is not None
        )

        logger.error(
            "Model initialization failed: %s",
            type(exc).__name__,
        )
