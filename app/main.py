import asyncio
import logging
import time

from contextlib import asynccontextmanager, suppress
from threading import Lock

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from prometheus_client import (
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from app.schemas import PredictRequest, PredictResponse
from app.model_loader import EXPECTED_FEATURES
from app.middleware import trace_request
from app.startup import initialize_model

from app.metrics import (
    REGISTRY,
    PREDICTIONS,
    INFERENCE_LATENCY,
    PREDICTION_UNCERTAINTY,
    MODEL_LOADED,
)


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)
prediction_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.predictor = None
    app.state.settings = None
    app.state.initialization_failed = False

    MODEL_LOADED.set(0)

    loading_task = asyncio.create_task(
        initialize_model(app)
    )

    try:
        yield

    finally:
        loading_task.cancel()

        with suppress(asyncio.CancelledError):
            await loading_task

        app.state.predictor = None
        app.state.settings = None

        MODEL_LOADED.set(0)


app = FastAPI(
    title="Fraud ML Serving",
    description="Versioned fraud inference service",
    version="1.0.0",
    lifespan=lifespan,
)


app.middleware("http")(trace_request)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError,
):

    errors = [
        {
            "loc": [
                part if isinstance(part, int) or part in (
                    "body", "query", "path", "header", "cookie",
                    "transaction_id", "features", *EXPECTED_FEATURES,
                ) else "<field>"
                for part in error["loc"]
            ],
            "type": error["type"],
            "msg": "Invalid request value",
        }
        for error in exc.errors()
    ]

    if request.url.path == "/predict":
        if any(
            error["loc"][:2] == ("body", "features")
            for error in exc.errors()
        ):
            PREDICTIONS.labels("invalid_features").inc()

    return JSONResponse(
        status_code=422,
        content={"detail": errors},
    )


@app.get("/health")
def health(request: Request):
    if getattr(request.app.state, "initialization_failed", False):
        raise HTTPException(
            status_code=503,
            detail="Model initialization failed; operator intervention required",
        )
    return {"status": "UP"}


@app.get("/ready")
def ready(request: Request):

    if request.app.state.predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    return {
        "status": "UP",
        "model_version": (
            request.app.state.settings.model_version
        ),
    }


@app.get("/metrics", include_in_schema=False)
def metrics():

    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request):

    predictor = request.app.state.predictor

    if predictor is None:
        PREDICTIONS.labels("unavailable").inc()

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    started = time.perf_counter()

    try:
        with prediction_lock:
            result = predictor.predict(payload.features)

        response = PredictResponse(
            transaction_id=payload.transaction_id,
            prediction=result.prediction,
            probability=result.probability,
            uncertainty=result.uncertainty,
            model_version=(
                request.app.state.settings.model_version
            ),
            inference_ms=int(
                (time.perf_counter() - started) * 1000
            ),
        )

    except Exception as exc:
        PREDICTIONS.labels("error").inc()

        logger.error(
            "Inference failed (%s), trace_id=%s",
            type(exc).__name__,
            request.state.trace_id,
        )

        raise HTTPException(
            status_code=503,
            detail="Prediction unavailable",
        ) from None

    finally:
        INFERENCE_LATENCY.observe(
            time.perf_counter() - started
        )

    PREDICTION_UNCERTAINTY.observe(
        response.uncertainty
    )

    PREDICTIONS.labels("success").inc()

    return response
