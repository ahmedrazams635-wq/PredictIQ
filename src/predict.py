"""Loading the saved model pipeline and producing predictions.

Used by both the FastAPI app (``app/``) and tests. This module never
retrains anything — it only loads the artifact produced by
``train.py`` and runs inference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import pandas as pd

import config


class ModelNotAvailableError(RuntimeError):
    """Raised when the saved model pipeline or metadata cannot be found/loaded."""


@dataclass
class LoadedModel:
    pipeline: object
    metadata: dict


def load_model(
    pipeline_path=config.MODEL_PIPELINE_PATH, metadata_path=config.MODEL_METADATA_PATH
) -> LoadedModel:
    """Load the saved model pipeline and its metadata from disk.

    Raises ``ModelNotAvailableError`` if either artifact is missing or
    cannot be deserialized, so callers (e.g. the API) can turn this into
    a clean error response instead of crashing.
    """
    try:
        pipeline = joblib.load(pipeline_path)
        with open(metadata_path) as f:
            metadata = json.load(f)
    except FileNotFoundError as exc:
        raise ModelNotAvailableError(
            f"Model artifact not found. Run train.py first. ({exc})"
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise ModelNotAvailableError(f"Failed to load model artifacts: {exc}") from exc

    return LoadedModel(pipeline=pipeline, metadata=metadata)


def record_to_dataframe(record: dict) -> pd.DataFrame:
    """Convert a single prediction request (dict) into a one-row dataframe
    with exactly the columns the pipeline expects, in a stable order.
    """
    row = {feature: record.get(feature) for feature in config.ALL_FEATURES}
    return pd.DataFrame([row], columns=config.ALL_FEATURES)


def predict_one(loaded_model: LoadedModel, record: dict) -> dict:
    """Predict churn for a single customer record.

    Returns a dict with the predicted label, numeric prediction and
    churn probability (when the underlying model supports it).
    """
    df = record_to_dataframe(record)
    prediction = int(loaded_model.pipeline.predict(df)[0])
    probability = None
    if hasattr(loaded_model.pipeline, "predict_proba"):
        probability = float(loaded_model.pipeline.predict_proba(df)[0, 1])

    return {
        "prediction": prediction,
        "predicted_label": config.POSITIVE_LABEL if prediction == 1 else "No",
        "churn_probability": probability,
    }


def predict_batch(loaded_model: LoadedModel, records: list[dict]) -> list[dict]:
    """Predict churn for a batch of customer records."""
    return [predict_one(loaded_model, record) for record in records]
