
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    Gauge,
)


REGISTRY = CollectorRegistry()


PREDICTIONS = Counter(
    "ml_predictions_total",
    "Prediction calls",
    ["outcome"],
    registry=REGISTRY,
)


INFERENCE_LATENCY = Histogram(
    "ml_inference_seconds",
    "Inference latency",
    registry=REGISTRY,
)


PREDICTION_UNCERTAINTY = Histogram(
    "ml_uncertainty",
    "Model uncertainty",
    buckets=(0, 0.1, 0.25, 0.5, 0.75, 1),
    registry=REGISTRY,
)


MODEL_LOADED = Gauge(
    "ml_model_loaded",
    "Whether the model is loaded and ready",
    registry=REGISTRY,
)


MODEL_LOADED.set(0)


for outcome in (
    "success",
    "error",
    "unavailable",
    "invalid_features",
):
    PREDICTIONS.labels(outcome)
