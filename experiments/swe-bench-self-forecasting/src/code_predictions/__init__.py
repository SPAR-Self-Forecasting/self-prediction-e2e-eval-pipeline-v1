"""code_predictions — self-forecasting experiment library."""

import litellm

litellm.suppress_debug_info = True

from code_predictions.summary import brier_decomposition, forecast_df, ground_truth_df
from code_predictions.types import (
    CompressedDescription,
    ExperimentConfig,
    ForecastRecord,
    ForecastVariables,
    GroundTruth,
    InstanceInfo,
    ModelSpec,
    PromptVariant,
    SWEBenchConfig,
)

__all__ = [
    "CompressedDescription",
    "ExperimentConfig",
    "ForecastRecord",
    "ForecastVariables",
    "GroundTruth",
    "InstanceInfo",
    "ModelSpec",
    "PromptVariant",
    "SWEBenchConfig",
    "brier_decomposition",
    "forecast_df",
    "ground_truth_df",
]
