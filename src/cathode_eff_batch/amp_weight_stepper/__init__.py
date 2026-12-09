"""L2-regularized gradient accumulation, norm clipping, and decayed weight stepping."""

from .contracts import (
    FEATURE_DIM,
    CompensatedSum,
    GradientAccumulator,
    StaleAccumulatorError,
    StepOutcome,
    predict_efficiency,
)
from .service import AmpWeightStepperService

__all__ = [
    "FEATURE_DIM",
    "AmpWeightStepperService",
    "CompensatedSum",
    "GradientAccumulator",
    "StaleAccumulatorError",
    "StepOutcome",
    "predict_efficiency",
]
