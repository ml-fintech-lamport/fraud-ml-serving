
import logging
import re

from mlflow import MlflowClient

from app.config import Settings
from app.model_security import load_verified_skops


logger = logging.getLogger(__name__)

EXPECTED_FEATURES = tuple(
    [f"V{i}" for i in range(1, 29)] + ["Amount"]
)


def load_model(settings: Settings):
    """Load and validate the configured fraud model."""

    logger.info("Loading fraud model")

    if settings.environment == "production":
        match = re.fullmatch(r"models:/([^/@]+)/([1-9][0-9]*)", settings.model_uri)
        if match is None:
            raise ValueError("Production requires a versioned MLflow model URI")
        name, version = match.groups()
        if version != settings.model_version:
            raise ValueError("Invalid production model version")
        metadata = MlflowClient().get_model_version(name, version)
        if (
            metadata.name != name
            or str(metadata.version) != version
            or (metadata.tags or {}).get("approved_for_production") != "yes"
        ):
            raise ValueError("Model version is not approved for production")

    elif settings.environment == "integration":
        logger.warning("Integration mode: model is not approved for financial decisions")

    # Load the model from MLflow or a local directory.
    model = load_verified_skops(settings.model_uri)

    # Verify that probability prediction is supported.
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Model does not support predict_proba")

    # Validate the feature names and their order.
    feature_names = tuple(
        getattr(model, "feature_names_in_", ())
    )

    if feature_names != EXPECTED_FEATURES:
        raise ValueError("Unexpected model feature schema")

    # Verify binary classification.
    if tuple(getattr(model, "classes_", ())) != (0, 1):
        raise ValueError("Unexpected model classes")

    # Verify calibrated members for uncertainty estimation.
    members = getattr(model, "calibrated_classifiers_", ())

    if len(members) != 3:
        raise ValueError("Expected three calibrated members")

    # Limit internal parallelism.
    for member in members:
        estimator = member.estimator

        if "n_jobs" in estimator.get_params():
            estimator.set_params(
                n_jobs=settings.inference_threads
            )

    logger.info("Fraud model loaded successfully")

    return model
