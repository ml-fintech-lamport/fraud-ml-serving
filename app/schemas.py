
import math
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from app.model_loader import EXPECTED_FEATURES


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(
    min_length=1,
    max_length=100,
    pattern=r"^\S+$",
    strict=True,
)

    features: dict[str, float]

    @field_validator("features", mode="before")
    @classmethod
    def validate_features(cls, value):
        if not isinstance(value, dict):
            raise ValueError("Features must be an object")

        if set(value) != set(EXPECTED_FEATURES):
            raise ValueError("Invalid feature schema")

        for name, number in value.items():
            if isinstance(number, bool):
                raise ValueError("Boolean features are not allowed")

            if not isinstance(number, (int, float)):
                raise ValueError("Features must be numeric")

            try:
                finite = math.isfinite(number)
            except OverflowError:
                finite = False

            if not finite:
                raise ValueError("Features must be finite")

        return value


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str
    prediction: Literal[0, 1]
    probability: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    model_version: str = Field(min_length=1)
    inference_ms: int = Field(ge=0)
