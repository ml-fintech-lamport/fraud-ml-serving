
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.config import Settings
from app.model_loader import EXPECTED_FEATURES


@dataclass(frozen=True)
class PredictionResult:
    prediction: int
    probability: float
    uncertainty: float


class Predictor:

    def __init__(self, model, settings: Settings):
        self.model = model
        self.threshold = settings.prediction_threshold
        self.members = model.calibrated_classifiers_

    def predict(
        self, features: dict[str, float]
    ) -> PredictionResult:

        # Validate the feature schema.
        if set(features) != set(EXPECTED_FEATURES):
            raise ValueError("Invalid feature schema")

        # Build a DataFrame in the expected feature order.
        frame = pd.DataFrame(
            [[features[name] for name in EXPECTED_FEATURES]],
            columns=EXPECTED_FEATURES,
            dtype=float,
        )

        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Features must be finite")

        # Calibrated fraud probability.
        probability = float(
            self.model.predict_proba(frame)[0, 1]
        )

        # Individual calibrated probabilities.
        member_probabilities = [
            float(member.predict_proba(frame)[0, 1])
            for member in self.members
        ]

        # Uncertainty based on member disagreement.
        uncertainty = float(
            np.clip(
                2.0 * np.std(member_probabilities, ddof=0),
                0.0,
                1.0,
            )
        )

        if not 0.0 <= probability <= 1.0:
            raise ValueError("Invalid model probability")

        if not 0.0 <= uncertainty <= 1.0:
            raise ValueError("Invalid model uncertainty")

        # Provisional technical classification.
        prediction = int(probability >= self.threshold)

        return PredictionResult(
            prediction=prediction,
            probability=probability,
            uncertainty=uncertainty,
        )
